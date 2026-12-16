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
 *  operator point x, each closed through one meson field at the hadron time
 *  t_K,
 *
 *    L1_p(x) = V(x) M1_p(t_K) W1(x)^dagger      (W1 = W_l)
 *    L2_p(x) = V(x) M2_p(t_K) W2(x)^dagger      (W2 = W_s, ls_wv kaon)
 *
 *  are contracted with a Gamma pair in the four structures of
 *  A2AFourQuarkContractionMT (sort0 2Tr cdiag, sort1 1Tr cdiag, sort2 2Tr
 *  cmix, sort3 1Tr cmix) and summed over space, for every t_K in
 *  translations and every operator time t_op = t_K + tau, tau = 0..tsep.
 *  Loops are built and closed one chunk at a time and never stored.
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
 *  ionames1 names one field of mes1 per momentum p; ionames2 names either
 *  as many fields of mes2 (p paired with p) or one (broadcast to every p).
 *
 *  The ranks sharing a time coordinate (a t-group) work only on the t_K
 *  whose window t_K + [0, maxTsep] reaches one of their operator times.
 *  For each, the group fetches from the sets the slices at t_K cut to the
 *  columns it can use (the low modes and the high modes at its local
 *  operator times), each cut fetched by one rank of the group and
 *  broadcast within it. fetch is collective over the grid, so the groups
 *  step together in rounds: round r fetches each group's r-th t_K, a group
 *  with fewer asking for nothing. Each group orders its t_K by position
 *  relative to its first local time, so with every t_K translated round r
 *  gives every group the same number of operator times and none waits on
 *  another.
 *
 *  gammas1/gammas2 pair by position as in A2AFourQuarkContractionMT;
 *  GammaMU and GammaMUGamma5 sum their four components.
 *
 *  Output: one file per (ionames1[p], tsep),
 *
 *    <output>/<name>_<ioname1>_t<tsep>.<traj>.h5
 *
 *  holding <name>_<g1>_<g2>_sort<n>_dt_<tK>: a length-nt correlator over
 *  tau, filled for tau = 0..tsep. Written by the boss rank after the ring
 *  reduce and gather.
 ******************************************************************************/
BEGIN_MODULE_NAMESPACE(MContraction)

class A2AFigureEightPar: Serializable
{
public:
    GRID_SERIALIZABLE_CLASS_MEMBERS(A2AFigureEightPar,
                                    std::string, v,
                                    std::string, w1,
                                    std::string, w2,
                                    std::string, mes1,
                                    std::string, mes2,
                                    std::string, ionames1,
                                    std::string, ionames2,
                                    std::string, translations,
                                    std::string, tseps,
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
    std::vector<std::string>                 gnames1_, gnames2_;
    std::vector<std::vector<Gamma::Algebra>> gammas1_, gammas2_;
    std::vector<std::string>                 ionames1_, ionames2_;
    std::vector<unsigned int>                field1_, field2_;
    std::vector<int>                         tseps_, translations_;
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

    ionames1_ = strToVec<std::string>(par().ionames1);
    ionames2_ = strToVec<std::string>(par().ionames2);
    if (ionames1_.empty() || (ionames2_.size() != 1 && ionames2_.size() != ionames1_.size()))
    {
        HADRONS_ERROR(Size, "ionames2 must hold one ioname or as many as ionames1");
    }
    field1_ = fieldIndex(par().mes1, ionames1_);
    field2_ = fieldIndex(par().mes2, ionames2_);

    tseps_ = strToVec<int>(par().tseps);
    if (tseps_.empty())
    {
        HADRONS_ERROR(Size, "empty tseps");
    }
    for (int ts: tseps_)
    {
        if (ts < 0 || ts >= nt)
        {
            HADRONS_ERROR(Range, "tsep " + std::to_string(ts) + " outside [0, nt)");
        }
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
    const int nTau       = maxTsep + 1;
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
            if (((tl0 + t - tK)%ntG + ntG)%ntG <= maxTsep)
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

    LOG(Message) << "K->pipi figure-8 contractions" << std::endl;
    LOG(Message) << "V: '" << par().v << "' W1: '" << par().w1 << "' W2: '"
                 << par().w2 << "'" << std::endl;
    LOG(Message) << "nHit = " << nHit << ", nLow = " << nLow << ", nLowS = "
                 << nLowS << std::endl;
    LOG(Message) << "Meson fields: '" << par().mes1 << "' (" << nmom1 << "), '"
                 << par().mes2 << "' (" << nmom2 << ")" << std::endl;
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
    sz.maxNmom    = nmom1;
    sz.maxBatches = maxBatches;
    sz.nVHigh     = 1;
    sz.nW         = 2;
    sz.nMF        = 2;
    sz.nPi        = maxBatches;
    sz.maxMFRows  = nW1;
    sz.maxMFCols  = std::max(cols1L, cols2L);

    startTimer("Allocate");
    ms.Allocate(grid, sz);
    ms.AllocateClose(gammas1_, gammas2_, tseps_);
    const size_t site = (size_t)ms.nxyz*nsc*nsc;
    deviceVector<scalar> loop1((size_t)maxBatches*site*nmom1);
    deviceVector<scalar> loop2((size_t)maxBatches*site*nmom2);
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

    // Both meson fields of one t_K, cut to this t-group's columns; an empty
    // request list on rounds past this group's last t_K.
    typedef typename A2ADistributedMatrix<ComplexD>::Request Request;
    std::vector<A2AMatrix<ComplexD>> mes1, mes2;
    uint64_t                         fetchBytes = 0;
    auto fetchMes = [&](const int round)
    {
        std::vector<Request> want1, want2;

        if (round < (int)groupTK.size())
        {
            const unsigned int tK = groupTK[round];

            for (auto n: field1_) want1.push_back({n, tK, load1});
            for (auto n: field2_) want2.push_back({n, tK, load2});
        }
        mesSet1.fetch(mes1, want1, &tGroup);
        mesSet2.fetch(mes2, want2, &tGroup);
        for (auto &m: mes1) fetchBytes += sizeof(ComplexD)*m.size();
        for (auto &m: mes2) fetchBytes += sizeof(ComplexD)*m.size();
    };
    auto loadMes = [&](const int mfIndex, std::vector<A2AMatrix<ComplexD>> &mats, const int cols)
    {
        std::vector<const scalar *> ptrs;
        for (auto &m: mats) ptrs.push_back(m.data());
        ms.LoadMesonField(mfIndex, ptrs, nW1, cols);
    };

    std::array<double, 2> loopTimings  = {};
    std::array<double, 2> closeTimings = {};
    std::array<double, 3> ringTimings  = {};

    // fetch is collective over the grid, so every rank runs as many rounds
    // as the group with the most t_K.
    RealD nRound = groupTK.size();
    grid->GlobalMax(nRound);
    for (int round = 0; round < (int)nRound; ++round)
    {
        startTimer("Fetch meson fields");
        fetchMes(round);
        stopTimer("Fetch meson fields");
        if (round >= (int)groupTK.size()) continue;

        const int tK = groupTK[round];

        std::vector<int> ops;
        for (int t = 0; t < nt; ++t)
        {
            if (((tl0 + t - tK)%ntG + ntG)%ntG <= maxTsep) ops.push_back(t);
        }

        startTimer("Load meson fields");
        loadMes(0, mes1, cols1L);
        loadMes(1, mes2, cols2L);
        stopTimer("Load meson fields");

        startTimer("Pack vectors");
        fields.clear();
        for (int h = 0; h < nHit; ++h)
        for (int sc = 0; sc < nsc; ++sc)
        {
            fields.push_back(nLow + (h*ntG + tK)*nsc + sc);
        }
        ms.PackVHigh(0, v, fields);
        stopTimer("Pack vectors");

        for (unsigned int c0 = 0; c0 < ops.size(); c0 += maxBatches)
        {
            int nb = std::min((int)ops.size() - (int)c0, maxBatches);
            std::vector<std::vector<int>>     cols1T(nb), cols2T(nb);
            std::vector<typename ModeSum::Batch> b1(nb), b2(nb);

            for (int j = 0; j < nb; ++j)
            {
                int t = ops[c0 + j];
                cols1T[j] = colsAt(nLow, t);
                cols2T[j] = colsAt(nLowS, t);
                b1[j] = {t, 0, 0, j, &loop1[0] + (size_t)j*site*nmom1};
                b2[j] = {t, 0, 1, j, &loop2[0] + (size_t)j*site*nmom2};
            }

            startTimer("Loops");
            for (unsigned int ib = 0; ib < blocks.size(); ++ib)
            {
                for (int j = 0; j < nb; ++j) ms.CutMesonField(j, 0, blockRows[ib], cols1T[j]);
                ms.Compute(nmom1, blocks[ib], b1, ib > 0, step2, &loopTimings);
                for (int j = 0; j < nb; ++j) ms.CutMesonField(j, 1, blockRows[ib], cols2T[j]);
                ms.Compute(nmom2, blocks[ib], b2, ib > 0, step2, &loopTimings);
            }
            stopTimer("Loops");

            std::vector<typename ModeSum::ClosePair> pairs;
            for (int j = 0; j < nb; ++j)
            {
                int t   = ops[c0 + j];
                int tau = ((tl0 + t - tK)%ntG + ntG)%ntG;
                for (int sep = 0; sep < nSep; ++sep)
                {
                    if (tau <= tseps_[sep])
                    {
                        pairs.push_back({t, tau, sep, b1[j].loop, b2[j].loop});
                    }
                }
            }

            startTimer("Close");
            ms.Close(nmom1, nmom2, pairs, &closeTimings);
            stopTimer("Close");
        }
    }

    std::vector<ComplexD> result;
    startTimer("Ring");
    ms.CloseRing(result, &ringTimings);
    stopTimer("Ring");

    // The VM keeps this module until the job ends; do not keep its buffers.
    ms.Deallocate();

    LOG(Message) << "MF fetch: " << (int)nRound << " rounds, "
                 << sizeString(fetchBytes) << " received by the boss" << std::endl;
    LOG(Message) << "Detail (us): step 1 " << loopTimings[0]
                 << ", step 2 " << loopTimings[1] << ", sites " << closeTimings[0]
                 << ", sum " << closeTimings[1] << ", reduce " << ringTimings[0]
                 << ", gather " << ringTimings[1] << ", d2h " << ringTimings[2] << std::endl;

    // result is [T][tau][sep][p][ig][sort] over global operator time T.
    startTimer("Write");
    if (grid->IsBoss())
    {
        for (int p = 0; p < nmom1; ++p)
        for (int sep = 0; sep < nSep; ++sep)
        {
            std::string stem = getName() + "_" + ionames1_[p] + "_t" + std::to_string(tseps_[sep]);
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
                for (int tau = 0; tau <= tseps_[sep]; ++tau)
                {
                    size_t T   = (tK + tau)%ntG;
                    size_t idx = ((((T*nTau + tau)*nSep + sep)*nmom1 + p)*nPr + ig)*4 + so;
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
