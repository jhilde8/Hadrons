/*
 * A2AFigureEight.hpp, part of Hadrons (https://github.com/aportelli/Hadrons)
 *
 * Copyright (C) 2015 - 2026
 *
 * Author: Jonas Hildebrand <jonas.hildebrand@uconn.edu>
 *
 * Hadrons is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 2 of the License, or
 * (at your option) any later version.
 *
 * Hadrons is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with Hadrons.  If not, see <http://www.gnu.org/licenses/>.
 *
 * See the full license in the file "LICENSE" in the top level distribution
 * directory.
 */

/*  END LEGAL */
#ifndef Hadrons_MContraction_A2AFigureEight_hpp_
#define Hadrons_MContraction_A2AFigureEight_hpp_

#include <Hadrons/Global.hpp>
#include <Hadrons/Module.hpp>
#include <Hadrons/ModuleFactory.hpp>
#include <Hadrons/A2AMatrix.hpp>
#include <Grid/algorithms/blas/A2AModeSum.h>
#include <numeric>

BEGIN_HADRONS_NAMESPACE

/******************************************************************************
 *  K->pipi type 1/2 (figure-8) contractions on the GPU. Two loops at the
 *  operator point x,
 *
 *    L1_p(x) = V(x) M1_p(t1) W1(x)^dagger       (W1 = W_l)
 *    L2(x)   = V(x) M2(t_K) W2(x)^dagger        (W2 = W_s, ls_wv kaon)
 *
 *  are contracted with a Gamma pair in the four structures of
 *  A2AFourQuarkContractionMT (sort0 2Tr cdiag, sort1 1Tr cdiag, sort2 2Tr
 *  cmix, sort3 1Tr cmix) and summed over space, for every t_K in
 *  translations and every operator time t_op = t_K + tau. Loops are built
 *  and closed one chunk at a time and never stored.
 *
 *  type selects the loops and the operator window:
 *
 *    0  t1 = t_K, tau = 0..tsep (both meson fields at t_K; the pairing
 *       Test_figure8_gpu checks against A2AFourQuarkContractionMT)
 *    1  one pion in each loop, tau = 0..tsep-1 (below)
 *    2  t1 = t_K + tsep, tau = 0..tsep-1; M1 the two-pion products of
 *       A2APixPi, labelled by the earlier pion time
 *
 *  Types 0 and 2: the rows of M1_p sit at t1 plus the row time mes1
 *  carries for the field (A2ADistributedMatrix::getRowTimes: 0 for single
 *  pions and A2APixPi's dR, Delta for dL), and the V high modes there close
 *  them. Fields sharing a row time form one stack and one loop build; the
 *  stacks fill consecutive momenta of one closer slab, so the kaon loop is
 *  built once per t_K and closed against all of them.
 *
 *  Type 1: for the pions at t1 = t_K + tsep and t1 + Delta (Delta in
 *  deltas), with t_a the time of the loop-1 pion and t_b the other,
 *
 *    L1_q(x) = V(x) pi_q(t_a) W_l(x)^dagger
 *    L2_q(x) = V(x) [pi_-q(t_b) K(t_K)] W_s(x)^dagger
 *
 *  closed q with q. The pi K product is formed on the device per t_K by
 *  A2AMatrixProduct, every q in one GEMM: the kaon cut to the t-group's
 *  columns times each pi_-q(t_b) cut to the kaon's rows (the low modes and
 *  the high block at t_K). It is written straight into the A2AModeSum stack
 *  loop 2 is built from and never visits the host. Each output is the
 *  state's A2APixPi name with q the loop-1 pion: dR for t_a = t1, dL for
 *  t_a = t1 + Delta (pionPairName). mes1 holds the pions (row time 0,
 *  every field's -q present) and serves both loops.
 *
 *  This module drives A2AModeSum directly, as A2AMesonField drives
 *  A2ASpatialSum: the blocking is exposed here.
 *
 *    maxRows     row block (V modes) of the loop build; bounds the cut
 *                meson field and the step-1 output, the two largest
 *                device buffers
 *    maxBatches  operator times built and closed together
 *    loopKernel  step 2 as the plain kernel instead of the batched GEMM
 *
 *  Inputs. v is the expanded V (nLow + nHit*nt*12), w1 and w2 the dense W
 *  sets (nLow + nHit*12, nLowS + nHit*12); nHit, nLow and nLowS are
 *  inferred from the three sizes. mes1 and mes2 are A2ADistributedMatrix
 *  sets in memory (MIO::LoadDistributedA2AMesonField), rows = the W1 modes
 *  (left), columns = the expanded V of the loop's flavour (right).
 *  ionames1 names one field of mes1 per momentum p, empty for every field
 *  of mes1 (e.g. all products of an A2APixPi set); ionames2 names either
 *  as many fields of mes2 (p paired with p, type 0 with one row time) or
 *  one (broadcast to every p; the only choice for types 1 and 2).
 *
 *  The ranks sharing a time coordinate (a t-group) work only on the t_K
 *  whose operator window reaches one of their operator times. For each,
 *  the group fetches from the sets the slices it needs (the kaon at t_K,
 *  then M1 at each t1) cut to the columns it can use (the low modes and
 *  the high modes at its local operator times), each cut fetched by one
 *  rank of the group and broadcast within it. fetch is collective over the
 *  grid, so the groups step together in rounds: round r fetches each
 *  group's r-th t_K, a group with fewer, or with no operator time in a
 *  t1's window, asking for nothing. Each group orders its t_K by position
 *  relative to its first local time, so with every t_K translated round r
 *  gives every group the same number of operator times and none waits on
 *  another.
 *
 *  gammas1/gammas2 pair by position as in A2AFourQuarkContractionMT;
 *  GammaMU and GammaMUGamma5 sum their four components.
 *
 *  Output: one file per (label, tsep), the label the ioname1 (types 0, 2)
 *  or the pion-pair name (type 1),
 *
 *    <output>/<name>_<label>_t<tsep>.<traj>.h5
 *
 *  holding <name>_<g1>_<g2>_sort<n>_dt_<tK>: a length-nt correlator over
 *  tau, filled over the type's window. Written by the boss rank after the
 *  ring reduce and gather.
 ******************************************************************************/
BEGIN_MODULE_NAMESPACE(MContraction)

class A2AFigureEightPar: Serializable
{
public:
    GRID_SERIALIZABLE_CLASS_MEMBERS(A2AFigureEightPar,
                                    int,         type,
                                    std::string, v,
                                    std::string, w1,
                                    std::string, w2,
                                    std::string, mes1,
                                    std::string, mes2,
                                    std::string, ionames1,
                                    std::string, ionames2,
                                    std::string, translations,
                                    std::string, tseps,
                                    std::string, deltas,
                                    std::string, gammas1,
                                    std::string, gammas2,
                                    int,         maxRows,
                                    int,         maxBatches,
                                    bool,        loopKernel,
                                    std::string, output);
};

class A2AFigureEightResult: Serializable
{
public:
    GRID_SERIALIZABLE_CLASS_MEMBERS(A2AFigureEightResult,
                                    std::vector<ComplexD>, correlator);
};

template <typename FImpl>
class TA2AFigureEight : public Module<A2AFigureEightPar>
{
public:
    FERM_TYPE_ALIASES(FImpl,);
public:
    TA2AFigureEight(const std::string name);
    virtual ~TA2AFigureEight(void){};
    virtual std::vector<std::string> getInput(void);
    virtual std::vector<std::string> getOutput(void);
    virtual void setup(void);
    virtual void execute(void);
private:
    static std::vector<Gamma::Algebra> gammaList(const std::string &name);
    static std::vector<int> parseTimes(const std::string &str, const int nt);
    // field index in the set mes of each ioname
    std::vector<unsigned int> fieldIndex(const std::string &mes,
                                         const std::vector<std::string> &ionames);
private:
    // Loop-1 fields with rows at t1 + rowTime, slab momenta p0 .. p0+n-1.
    struct RowGroup
    {
        int rowTime, p0, n;
    };
    // Loop-1 slices at t1 = t_K + dt, closed for the tsep indices seps,
    // whose operator windows end at tau = maxTau at most.
    struct Stage
    {
        int              dt, maxTau;
        std::vector<int> seps;
    };
private:
    std::vector<std::string>                 gnames1_, gnames2_;
    std::vector<std::vector<Gamma::Algebra>> gammas1_, gammas2_;
    std::vector<std::string>                 ionames1_, ionames2_;
    std::vector<unsigned int>                field1_, field2_;
    std::vector<int>                         tseps_, lastTau_, translations_, deltas_;
    // slab momentum -> ionames1 index, and back
    std::vector<unsigned int>                order1_, slab1_;
    // type 1: ionames1 index of each field's -q
    std::vector<unsigned int>                partner1_;
    std::vector<RowGroup>                    groups1_;
    std::vector<Stage>                       stages_;
    // output labels and their slab momenta
    std::vector<std::string>                 outNames_;
    std::vector<unsigned int>                outSlab_;
};

MODULE_REGISTER(A2AFigureEight, ARG(TA2AFigureEight<FIMPL>), MContraction);

/******************************************************************************
 *                     TA2AFigureEight implementation                         *
 ******************************************************************************/
template <typename FImpl>
TA2AFigureEight<FImpl>::TA2AFigureEight(const std::string name)
: Module<A2AFigureEightPar>(name)
{}

template <typename FImpl>
std::vector<std::string> TA2AFigureEight<FImpl>::getInput(void)
{
    return {par().v, par().w1, par().w2, par().mes1, par().mes2};
}

template <typename FImpl>
std::vector<std::string> TA2AFigureEight<FImpl>::getOutput(void)
{
    return {};
}

// As A2AFourQuarkContractionMT: GammaMU and GammaMUGamma5 are four
// components summed with the same mu on both sides.
template <typename FImpl>
std::vector<Gamma::Algebra> TA2AFigureEight<FImpl>::gammaList(const std::string &name)
{
    if (name == "GammaMU")
    {
        return {Gamma::Algebra::GammaX, Gamma::Algebra::GammaY,
                Gamma::Algebra::GammaZ, Gamma::Algebra::GammaT};
    }
    if (name == "GammaMUGamma5")
    {
        return {Gamma::Algebra::GammaXGamma5, Gamma::Algebra::GammaYGamma5,
                Gamma::Algebra::GammaZGamma5, Gamma::Algebra::GammaTGamma5};
    }
    return strToVec<Gamma::Algebra>(name);
}

// Space-separated times or inclusive ranges a..b; empty means all.
template <typename FImpl>
std::vector<int> TA2AFigureEight<FImpl>::parseTimes(const std::string &str, const int nt)
{
    std::vector<int> times;

    if (str.empty())
    {
        times.resize(nt);
        std::iota(times.begin(), times.end(), 0);
        return times;
    }
    for (auto &tok: strToVec<std::string>(str))
    {
        auto pos = tok.find("..");
        int  a   = std::stoi(tok.substr(0, pos));
        int  b   = (pos == std::string::npos) ? a : std::stoi(tok.substr(pos + 2));

        if (a < 0 || b >= nt || a > b)
        {
            HADRONS_ERROR(Range, "bad time range '" + tok + "'");
        }
        for (int t = a; t <= b; t++) times.push_back(t);
    }
    std::sort(times.begin(), times.end());
    times.erase(std::unique(times.begin(), times.end()), times.end());

    return times;
}

template <typename FImpl>
std::vector<unsigned int> TA2AFigureEight<FImpl>::fieldIndex(const std::string &mes,
                                                             const std::vector<std::string> &ionames)
{
    const auto                &set   = envGet(A2ADistributedMatrix<ComplexD>, mes);
    const auto                &names = set.getNames();
    std::vector<unsigned int> index;

    for (auto &ioname: ionames)
    {
        auto it = std::find(names.begin(), names.end(), ioname);

        if (it == names.end())
        {
            HADRONS_ERROR(Definition, "'" + mes + "' has no field '" + ioname + "'");
        }
        index.push_back(it - names.begin());
    }

    return index;
}

template <typename FImpl>
void TA2AFigureEight<FImpl>::setup(void)
{
    const int nt = env().getDim().back();

    if (par().type < 0 || par().type > 2)
    {
        HADRONS_ERROR(Argument, "type must be 0, 1 or 2");
    }

    gnames1_ = strToVec<std::string>(par().gammas1);
    gnames2_ = strToVec<std::string>(par().gammas2);
    if (gnames1_.empty() || gnames1_.size() != gnames2_.size())
    {
        HADRONS_ERROR(Size, "gammas1 and gammas2 must pair one to one");
    }
    gammas1_.clear();
    gammas2_.clear();
    for (unsigned int ig = 0; ig < gnames1_.size(); ++ig)
    {
        gammas1_.push_back(gammaList(gnames1_[ig]));
        gammas2_.push_back(gammaList(gnames2_[ig]));
        if (gammas1_.back().size() != gammas2_.back().size())
        {
            HADRONS_ERROR(Size, "gamma pair " + gnames1_[ig] + " x " + gnames2_[ig]
                                + " has unequal component counts");
        }
    }

    // an empty ionames1 takes every field of mes1
    const auto &set1 = envGet(A2ADistributedMatrix<ComplexD>, par().mes1);
    ionames1_ = strToVec<std::string>(par().ionames1);
    ionames2_ = strToVec<std::string>(par().ionames2);
    if (ionames1_.empty())
    {
        ionames1_ = set1.getNames();
    }
    if (ionames1_.empty() || (ionames2_.size() != 1 && ionames2_.size() != ionames1_.size()))
    {
        HADRONS_ERROR(Size, "ionames2 must hold one ioname or as many as ionames1");
    }
    field1_ = fieldIndex(par().mes1, ionames1_);
    field2_ = fieldIndex(par().mes2, ionames2_);

    // Loop-1 fields grouped by row time, in order of first appearance; the
    // fields of a group are consecutive slab momenta.
    const auto &rowTime = set1.getRowTimes();
    order1_.clear();
    groups1_.clear();
    for (unsigned int p = 0; p < field1_.size(); ++p)
    {
        if (std::find(order1_.begin(), order1_.end(), p) != order1_.end()) continue;

        RowGroup g = {(int)rowTime[field1_[p]], (int)order1_.size(), 0};
        for (unsigned int q = p; q < field1_.size(); ++q)
        {
            if ((int)rowTime[field1_[q]] == g.rowTime)
            {
                order1_.push_back(q);
                g.n++;
            }
        }
        groups1_.push_back(g);
    }
    slab1_.resize(order1_.size());
    for (unsigned int k = 0; k < order1_.size(); ++k) slab1_[order1_[k]] = k;
    if (ionames2_.size() != 1 && (par().type != 0 || groups1_.size() != 1))
    {
        HADRONS_ERROR(Size, "ionames2 must hold one ioname for types 1 and 2 or "
                            "for loop-1 fields at several row times");
    }

    // type 1: Delta list and pi_-q of every pi_q
    deltas_ = strToVec<int>(par().deltas);
    partner1_.clear();
    if (par().type == 1)
    {
        if (groups1_.size() != 1 || groups1_[0].rowTime != 0)
        {
            HADRONS_ERROR(Definition, "type 1 needs single pions (row time 0) in '"
                                      + par().mes1 + "'");
        }
        if (deltas_.empty())
        {
            HADRONS_ERROR(Size, "type 1 needs deltas");
        }
        for (int delta: deltas_)
        {
            if (delta < 1 || delta >= nt)
            {
                HADRONS_ERROR(Range, "Delta " + std::to_string(delta) + " outside [1, nt)");
            }
        }
        partner1_ = momentumPartners(ionames1_);
    }
    else if (!deltas_.empty())
    {
        HADRONS_ERROR(Argument, "deltas is for type 1 only");
    }

    // output labels: the loop-1 fields (types 0, 2) or, for type 1, the
    // pion-pair name of each (Delta, order, q) at slab momentum
    // (d*2 + order)*nmom1 + q
    outNames_.clear();
    outSlab_.clear();
    if (par().type == 1)
    {
        for (unsigned int d = 0; d < deltas_.size(); ++d)
        for (unsigned int o = 0; o < 2; ++o)
        for (unsigned int q = 0; q < ionames1_.size(); ++q)
        {
            outNames_.push_back(pionPairName(parseMomentumName(ionames1_[q]).p, o, deltas_[d]));
            outSlab_.push_back(outSlab_.size());
        }
    }
    else
    {
        outNames_ = ionames1_;
        outSlab_  = slab1_;
    }

    tseps_ = strToVec<int>(par().tseps);
    if (tseps_.empty())
    {
        HADRONS_ERROR(Size, "empty tseps");
    }
    for (int ts: tseps_)
    {
        if (ts < 0 || ts >= nt || (par().type != 0 && ts < 1))
        {
            HADRONS_ERROR(Range, "tsep " + std::to_string(ts) + " outside ["
                                 + std::to_string(par().type != 0) + ", nt)");
        }
    }

    // type 0: one loop-1 slice at t_K for every tsep, tau = 0..tsep.
    // types 1, 2: the pions from t_K + tsep for each tsep, tau = 0..tsep-1.
    lastTau_.clear();
    stages_.clear();
    for (int sep = 0; sep < (int)tseps_.size(); ++sep)
    {
        lastTau_.push_back(tseps_[sep] - (par().type != 0));
        if (par().type != 0)
        {
            stages_.push_back({tseps_[sep], lastTau_[sep], {sep}});
        }
    }
    if (par().type == 0)
    {
        std::vector<int> seps(tseps_.size());
        std::iota(seps.begin(), seps.end(), 0);
        stages_.push_back({0, *std::max_element(lastTau_.begin(), lastTau_.end()), seps});
    }

    translations_ = parseTimes(par().translations, nt);

    if (par().maxRows <= 0 || par().maxBatches <= 0)
    {
        HADRONS_ERROR(Argument, "maxRows and maxBatches must be positive");
    }
}

template <typename FImpl>
void TA2AFigureEight<FImpl>::execute(void)
{
    typedef typename FImpl::SiteSpinor vobj;
    typedef A2AModeSum<vobj>           ModeSum;
    typedef typename ModeSum::scalar   scalar;

    auto &v  = envGet(std::vector<FermionField>, par().v);
    auto &w1 = envGet(std::vector<FermionField>, par().w1);
    auto &w2 = envGet(std::vector<FermionField>, par().w2);

    const auto &mesSet1 = envGet(A2ADistributedMatrix<ComplexD>, par().mes1);
    const auto &mesSet2 = envGet(A2ADistributedMatrix<ComplexD>, par().mes2);

    GridBase *grid = envGetGrid(FermionField);

    const int nsc = Ns*Nc;
    const int nd  = grid->Nd();
    const int ntG = env().getDim().back();
    const int nt  = grid->LocalDimensions()[nd - 1];
    const int tl0 = grid->LocalStarts()[nd - 1];

    // |V| - |W1| = nHit*nsc*(ntG - 1) fixes nHit, then each low count.
    const int nV  = v.size();
    const int nW1 = w1.size();
    const int nW2 = w2.size();
    if (nV <= nW1 || (nV - nW1) % (nsc*(ntG - 1)) != 0)
    {
        HADRONS_ERROR(Size, "vector sizes |v| = " + std::to_string(nV) + ", |w1| = "
                            + std::to_string(nW1) + " are not an expanded/dense pair");
    }
    const int nHit  = (nV - nW1)/(nsc*(ntG - 1));
    const int nHigh = nHit*nsc;
    const int nLow  = nW1 - nHigh;
    const int nLowS = nW2 - nHigh;
    if (nLow < 0 || nLowS < 0)
    {
        HADRONS_ERROR(Size, "w1 or w2 is smaller than its high-mode block");
    }
    const int cols1 = nV;
    const int cols2 = nLowS + nHigh*ntG;
    if ((int)mesSet1.getNi() != nW1 || (int)mesSet1.getNj() != cols1
        || (int)mesSet2.getNi() != nW1 || (int)mesSet2.getNj() != cols2)
    {
        HADRONS_ERROR(Size, "meson fields '" + par().mes1 + "' ("
                            + std::to_string(mesSet1.getNi()) + "x" + std::to_string(mesSet1.getNj())
                            + ") and '" + par().mes2 + "' (" + std::to_string(mesSet2.getNi())
                            + "x" + std::to_string(mesSet2.getNj()) + ") do not match the vectors ("
                            + std::to_string(nW1) + "x" + std::to_string(cols1) + ", "
                            + std::to_string(nW1) + "x" + std::to_string(cols2) + ")");
    }
    // A t-group receives only the meson-field columns it can cut: the low
    // modes and the high modes at its local operator times, compacted as
    // [low | (hit, local t, sc)].
    const int cols1L = nLow  + nHigh*nt;
    const int cols2L = nLowS + nHigh*nt;

    const int nmom1      = ionames1_.size();
    const int nmom2      = ionames2_.size();
    const int nSep       = tseps_.size();
    const int nPr        = gammas1_.size();
    const int maxTsep    = *std::max_element(tseps_.begin(), tseps_.end());
    const int maxTau     = *std::max_element(lastTau_.begin(), lastTau_.end());
    const int nTau       = maxTsep + 1;
    int       maxGroup   = 0;
    for (auto &g: groups1_) maxGroup = std::max(maxGroup, g.n);
    const bool type1     = (par().type == 1);
    const int  nMomC     = outNames_.size();
    const int maxRows    = std::min(par().maxRows, std::max(nLow, nHigh));
    const int maxBatches = par().maxBatches;
    const A2AModeSumStep2 step2 = par().loopKernel ? A2AModeSumStep2::LoopKernel
                                                   : A2AModeSumStep2::LoopGemm;

    // This rank's t-group (ranks sharing its time coordinate) and the t_K
    // it works on: those whose window reaches a local operator time.
    Coordinate tGroupProcs = grid->_processors;
    tGroupProcs[nd - 1] = 1;
    int                   tGroupIndex;
    CartesianCommunicator tGroup(tGroupProcs, *grid, tGroupIndex);
    std::vector<int>      groupTK;
    for (int tK: translations_)
    {
        for (int t = 0; t < nt; ++t)
        {
            if (((tl0 + t - tK)%ntG + ntG)%ntG <= maxTau)
            {
                groupTK.push_back(tK);
                break;
            }
        }
    }
    // Ordered by position relative to the group, so that with every t_K
    // translated round r has the same operator times in every group.
    auto rel = [tl0, ntG](const int tK) { return ((tl0 - tK)%ntG + ntG)%ntG; };
    std::stable_sort(groupTK.begin(), groupTK.end(),
                     [&rel](const int a, const int b) { return rel(a) < rel(b); });

    LOG(Message) << "K->pipi figure-8 contractions, type " << par().type << std::endl;
    LOG(Message) << "V: '" << par().v << "' W1: '" << par().w1 << "' W2: '"
                 << par().w2 << "'" << std::endl;
    LOG(Message) << "nHit = " << nHit << ", nLow = " << nLow << ", nLowS = "
                 << nLowS << std::endl;
    LOG(Message) << "Meson fields: '" << par().mes1 << "' (" << nmom1 << "), '"
                 << par().mes2 << "' (" << nmom2 << ")" << std::endl;
    for (auto &g: groups1_)
    {
        LOG(Message) << "  " << g.n << " loop-1 fields with rows at t1 + "
                     << g.rowTime << std::endl;
    }
    if (type1)
    {
        LOG(Message) << "pi K products on the device, deltas: " << par().deltas << std::endl;
    }
    LOG(Message) << "t_K: " << translations_.size() << " times (" << groupTK.size()
                 << " in this t-group), tseps: " << par().tseps << std::endl;
    LOG(Message) << "maxRows = " << maxRows << ", maxBatches = " << maxBatches
                 << ", step 2 = " << (par().loopKernel ? "kernel" : "GEMM") << std::endl;

    ModeSum ms;
    A2AModeSumSizes sz;
    sz.nLowV      = nLow;
    sz.nHighV     = nHigh;
    sz.maxRows    = maxRows;
    sz.maxK       = std::max(nW1, nW2);
    sz.maxNmom    = type1 ? nmom1 : std::max(maxGroup, nmom2);
    sz.maxBatches = maxBatches;
    sz.nVHigh     = type1 ? 2 : 1;
    sz.nW         = 2;
    sz.nMF        = 2;
    sz.nPi        = maxBatches;
    sz.maxMFRows  = nW1;
    sz.maxMFCols  = std::max(cols1L, cols2L);

    startTimer("Allocate");
    ms.Allocate(grid, sz);
    ms.AllocateClose(gammas1_, gammas2_, tseps_, nMomC);
    // types 0, 2: loop 2 at every local operator time of a t_K, kept for
    // all stages; type 1: loop 2 per chunk, as loop 1
    const size_t site = (size_t)ms.nxyz*nsc*nsc;
    deviceVector<scalar> loop1((size_t)maxBatches*site*maxGroup);
    deviceVector<scalar> loop2(type1 ? (size_t)maxBatches*site*nmom1 : (size_t)nt*site*nmom2);
    A2AMatrixProduct<scalar> prod;
    if (type1)
    {
        prod.Allocate(nW1, cols2L, nmom1);
    }
    stopTimer("Allocate");

    startTimer("Pack vectors");
    std::vector<int> fields(nLow);
    std::iota(fields.begin(), fields.end(), 0);
    ms.PackVLow(v, fields);
    fields.resize(nW1);
    std::iota(fields.begin(), fields.end(), 0);
    ms.PackW(0, w1, fields);
    fields.resize(nW2);
    std::iota(fields.begin(), fields.end(), 0);
    ms.PackW(1, w2, fields);
    stopTimer("Pack vectors");

    // Meson-field rows of each row block: the low modes, then the high
    // block after nLow, in the order the V packs use.
    std::vector<typename ModeSum::RowBlock> blocks = ms.RowBlocks(maxRows);
    std::vector<std::vector<int>> blockRows(blocks.size());
    for (unsigned int ib = 0; ib < blocks.size(); ++ib)
    {
        for (int r = 0; r < blocks[ib].n; ++r)
        {
            blockRows[ib].push_back((blocks[ib].high ? nLow : 0) + blocks[ib].i0 + r);
        }
    }

    // Meson-field columns this t-group fetches, in the compacted order.
    auto groupCols = [nsc, nHit, nt, ntG, tl0](const int nLowW)
    {
        std::vector<unsigned int> cols(nLowW);
        std::iota(cols.begin(), cols.end(), 0);
        for (int h = 0; h < nHit; ++h)
        for (int t = 0; t < nt; ++t)
        for (int sc = 0; sc < nsc; ++sc)
        {
            cols.push_back(nLowW + (h*ntG + tl0 + t)*nsc + sc);
        }
        return cols;
    };
    const std::vector<unsigned int> load1 = groupCols(nLow), load2 = groupCols(nLowS);

    // Columns of the compacted meson field at local operator time t: low,
    // then the high block at t.
    auto colsAt = [nsc, nHit, nt](const int nLowW, const int t)
    {
        std::vector<int> cols(nLowW);
        std::iota(cols.begin(), cols.end(), 0);
        for (int h = 0; h < nHit; ++h)
        for (int sc = 0; sc < nsc; ++sc)
        {
            cols.push_back(nLowW + (h*nt + t)*nsc + sc);
        }
        return cols;
    };

    // Cuts from one set; want is empty when this group has no use for a
    // fetch every group makes.
    typedef typename A2ADistributedMatrix<ComplexD>::Request Request;
    std::vector<A2AMatrix<ComplexD>> mes1, mes2;
    uint64_t                         fetchBytes = 0;
    auto fetchSet = [&](const A2ADistributedMatrix<ComplexD> &set,
                        std::vector<A2AMatrix<ComplexD>> &mats, const std::vector<Request> &want)
    {
        startTimer("Fetch meson fields");
        set.fetch(mats, want, &tGroup);
        stopTimer("Fetch meson fields");
        for (auto &m: mats) fetchBytes += sizeof(ComplexD)*m.size();
    };
    auto loadMes = [&](const int mfIndex, const std::vector<A2AMatrix<ComplexD>> &mats,
                       const int p0, const int n, const int cols)
    {
        std::vector<const scalar *> ptrs;
        for (int p = p0; p < p0 + n; ++p) ptrs.push_back(mats[p].data());
        startTimer("Load meson fields");
        ms.LoadMesonField(mfIndex, ptrs, nW1, cols);
        stopTimer("Load meson fields");
    };
    // V high modes at hadron time th into slot vIndex, repacked only when
    // th changes.
    std::array<int, 2> packedTh = {-1, -1};
    auto packHigh = [&](const int vIndex, const int th)
    {
        if (th == packedTh[vIndex]) return;
        startTimer("Pack vectors");
        fields.clear();
        for (int h = 0; h < nHit; ++h)
        for (int sc = 0; sc < nsc; ++sc)
        {
            fields.push_back(nLow + (h*ntG + th)*nsc + sc);
        }
        ms.PackVHigh(vIndex, v, fields);
        stopTimer("Pack vectors");
        packedTh[vIndex] = th;
    };

    std::array<double, 2> loopTimings  = {};
    std::array<double, 2> closeTimings = {};
    std::array<double, 3> ringTimings  = {};

    // Loop slices at local operator times ts (at most maxBatches) from
    // stack mf, V high slot vh and W set w, slice j written to out[j].
    auto buildLoops = [&](const int mf, const int vh, const int w, const int nmom,
                          const int nLowW, const std::vector<int> &ts,
                          const std::vector<scalar *> &out)
    {
        const int                            nb = ts.size();
        std::vector<std::vector<int>>        cols(nb);
        std::vector<typename ModeSum::Batch> b(nb);

        for (int j = 0; j < nb; ++j)
        {
            cols[j] = colsAt(nLowW, ts[j]);
            b[j]    = {ts[j], vh, w, j, out[j]};
        }
        startTimer("Loops");
        for (unsigned int ib = 0; ib < blocks.size(); ++ib)
        {
            for (int j = 0; j < nb; ++j) ms.CutMesonField(j, mf, blockRows[ib], cols[j]);
            ms.Compute(nmom, blocks[ib], b, ib > 0, step2, &loopTimings);
        }
        stopTimer("Loops");
    };

    // fetch is collective over the grid, so every rank runs as many rounds
    // as the group with the most t_K, each with one kaon fetch and one
    // loop-1 fetch per stage.
    RealD nRound = groupTK.size();
    grid->GlobalMax(nRound);
    for (int round = 0; round < (int)nRound; ++round)
    {
        const bool           active = round < (int)groupTK.size();
        const int            tK     = active ? groupTK[round] : 0;
        auto                 tauOf  = [tl0, tK, ntG](const int t) { return ((tl0 + t - tK)%ntG + ntG)%ntG; };
        std::vector<int>     ops;
        std::vector<Request> want;

        if (active)
        {
            for (int t = 0; t < nt; ++t)
            {
                if (tauOf(t) <= maxTau) ops.push_back(t);
            }
            for (auto n: field2_) want.push_back({n, (unsigned int)tK, load2});
        }
        fetchSet(mesSet2, mes2, want);

        // types 0, 2: the kaon loop at every operator time of t_K
        if (active && !type1)
        {
            loadMes(1, mes2, 0, nmom2, cols2L);
            packHigh(0, tK);
            for (unsigned int c0 = 0; c0 < ops.size(); c0 += maxBatches)
            {
                const int             nb = std::min((int)ops.size() - (int)c0, maxBatches);
                std::vector<int>      ts(ops.begin() + c0, ops.begin() + c0 + nb);
                std::vector<scalar *> out;

                for (int j = 0; j < nb; ++j)
                {
                    out.push_back(&loop2[0] + (size_t)(c0 + j)*site*nmom2);
                }
                buildLoops(1, 0, 1, nmom2, nLowS, ts, out);
            }
        }

        // type 1: the kaon is the right factor of every pi K product of t_K,
        // whose pions are cut to its rows (low, then the high block at t_K)
        std::vector<unsigned int> kRows;
        if (active && type1)
        {
            kRows.resize(nLow);
            std::iota(kRows.begin(), kRows.end(), 0);
            for (int h = 0; h < nHit; ++h)
            for (int sc = 0; sc < nsc; ++sc)
            {
                kRows.push_back(nLow + (h*ntG + tK)*nsc + sc);
            }
            startTimer("Products");
            prod.PackRight(mes2[0].data());
            stopTimer("Products");
        }

        // loop 1 per stage and row group, closed against the kaon loop; for
        // type 1 per stage, Delta and order
        for (auto &st: stages_)
        {
            const unsigned int        t1 = (tK + st.dt)%ntG;
            std::vector<int>          sel;
            std::vector<unsigned int> times = {t1};

            for (unsigned int k = 0; k < ops.size(); ++k)
            {
                if (tauOf(ops[k]) <= st.maxTau) sel.push_back(k);
            }
            if (type1)
            {
                for (int delta: deltas_) times.push_back((t1 + delta)%ntG);
            }
            // type 1: at each pion time, the loop-1 cut of every field, then
            // its cut to the kaon's rows
            want.clear();
            if (!sel.empty() && type1)
            {
                for (auto t: times)
                {
                    for (auto n: field1_) want.push_back({n, t, load1});
                    for (auto n: field1_) want.push_back({n, t, kRows});
                }
            }
            else if (!sel.empty())
            {
                for (auto p: order1_) want.push_back({field1_[p], t1, load1});
            }
            fetchSet(mesSet1, mes1, want);
            if (sel.empty()) continue;

            if (type1)
            {
                // mes1 index of field q at times[i], cut c (0 loop 1, 1 kaon rows)
                auto at    = [nmom1](const int i, const int c, const int q)
                             { return (i*2 + c)*nmom1 + q; };
                int  stack = -1, product = -1;

                // order 0: loop 1 at t1, product at t1 + Delta; order 1 the
                // reverse. Loop over Delta inside so one side stays loaded.
                for (int o = 0; o < 2; ++o)
                for (unsigned int d = 0; d < deltas_.size(); ++d)
                {
                    const int ia = (o == 0) ? 0 : d + 1;
                    const int ib = (o == 0) ? d + 1 : 0;
                    const int p0 = (d*2 + o)*nmom1;

                    if (ia != stack)
                    {
                        loadMes(0, mes1, at(ia, 0, 0), nmom1, cols1L);
                        stack = ia;
                    }
                    if (ib != product)
                    {
                        startTimer("Products");
                        for (int q = 0; q < nmom1; ++q)
                        {
                            prod.PackLeft(q, mes1[at(ib, 1, partner1_[q])].data());
                        }
                        prod.Multiply(ms.MesonFieldWindow(1, nmom1, nW1, cols2L));
                        stopTimer("Products");
                        product = ib;
                    }
                    packHigh(0, times[ia]);
                    packHigh(1, times[ib]);
                    for (unsigned int c0 = 0; c0 < sel.size(); c0 += maxBatches)
                    {
                        const int                                nb = std::min((int)sel.size() - (int)c0, maxBatches);
                        std::vector<int>                         ts;
                        std::vector<scalar *>                    out1, out2;
                        std::vector<typename ModeSum::ClosePair> pairs;

                        for (int j = 0; j < nb; ++j)
                        {
                            ts.push_back(ops[sel[c0 + j]]);
                            out1.push_back(&loop1[0] + (size_t)j*site*nmom1);
                            out2.push_back(&loop2[0] + (size_t)j*site*nmom1);
                        }
                        buildLoops(0, 0, 0, nmom1, nLow, ts, out1);
                        buildLoops(1, 1, 1, nmom1, nLowS, ts, out2);
                        for (int j = 0; j < nb; ++j)
                        {
                            const int tau = tauOf(ts[j]);

                            for (int sep: st.seps)
                            {
                                if (tau <= lastTau_[sep])
                                {
                                    pairs.push_back({ts[j], tau, sep, p0, out1[j], out2[j]});
                                }
                            }
                        }
                        startTimer("Close");
                        ms.Close(nmom1, nmom1, pairs, &closeTimings);
                        stopTimer("Close");
                    }
                }
                continue;
            }

            for (auto &g: groups1_)
            {
                loadMes(0, mes1, g.p0, g.n, cols1L);
                packHigh(0, (t1 + g.rowTime)%ntG);
                for (unsigned int c0 = 0; c0 < sel.size(); c0 += maxBatches)
                {
                    const int                                nb = std::min((int)sel.size() - (int)c0, maxBatches);
                    std::vector<int>                         ts;
                    std::vector<scalar *>                    out;
                    std::vector<typename ModeSum::ClosePair> pairs;

                    for (int j = 0; j < nb; ++j)
                    {
                        ts.push_back(ops[sel[c0 + j]]);
                        out.push_back(&loop1[0] + (size_t)j*site*g.n);
                    }
                    buildLoops(0, 0, 0, g.n, nLow, ts, out);
                    for (int j = 0; j < nb; ++j)
                    {
                        const int tau = tauOf(ts[j]);

                        for (int sep: st.seps)
                        {
                            if (tau <= lastTau_[sep])
                            {
                                pairs.push_back({ts[j], tau, sep, g.p0, out[j],
                                                 &loop2[0] + (size_t)sel[c0 + j]*site*nmom2});
                            }
                        }
                    }
                    startTimer("Close");
                    ms.Close(g.n, nmom2, pairs, &closeTimings);
                    stopTimer("Close");
                }
            }
        }
    }

    std::vector<ComplexD> result;
    startTimer("Ring");
    ms.CloseRing(result, &ringTimings);
    stopTimer("Ring");

    // The VM keeps this module until the job ends; do not keep its buffers.
    ms.Deallocate();
    prod.Deallocate();

    LOG(Message) << "MF fetch: " << (int)nRound << " rounds, "
                 << sizeString(fetchBytes) << " received by the boss" << std::endl;
    LOG(Message) << "Detail (us): step 1 " << loopTimings[0]
                 << ", step 2 " << loopTimings[1] << ", sites " << closeTimings[0]
                 << ", sum " << closeTimings[1] << ", reduce " << ringTimings[0]
                 << ", gather " << ringTimings[1] << ", d2h " << ringTimings[2] << std::endl;

    // result is [T][tau][sep][slab p][ig][sort] over global operator time T.
    startTimer("Write");
    if (grid->IsBoss())
    {
        for (int p = 0; p < nMomC; ++p)
        for (int sep = 0; sep < nSep; ++sep)
        {
            std::string stem = getName() + "_" + outNames_[p] + "_t" + std::to_string(tseps_[sep]);
            std::string filename = par().output + "/"
                                   + ModuleBase::resultFilename(stem, vm().getTrajectory());

            LOG(Message) << "Saving correlators to '" << filename << "'" << std::endl;
            makeFileDir(filename);
            ResultWriter writer(filename);

            for (int tK: translations_)
            for (int ig = 0; ig < nPr; ++ig)
            for (int so = 0; so < 4; ++so)
            {
                A2AFigureEightResult out;
                out.correlator.assign(ntG, ComplexD(0., 0.));
                for (int tau = 0; tau <= lastTau_[sep]; ++tau)
                {
                    size_t T   = (tK + tau)%ntG;
                    size_t idx = ((((T*nTau + tau)*nSep + sep)*nMomC + outSlab_[p])*nPr + ig)*4 + so;
                    out.correlator[tau] = result[idx];
                }
                std::string dataSet = getName() + "_" + gnames1_[ig] + "_" + gnames2_[ig]
                                      + "_sort" + std::to_string(so) + "_dt_" + std::to_string(tK);
                write(writer, dataSet, out);
            }
        }
    }
    grid->Barrier();
    stopTimer("Write");
}

END_MODULE_NAMESPACE

END_HADRONS_NAMESPACE

#endif // Hadrons_MContraction_A2AFigureEight_hpp_
