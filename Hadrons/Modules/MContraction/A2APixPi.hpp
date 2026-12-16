/*
 * A2APixPi.hpp, part of Hadrons (https://github.com/aportelli/Hadrons)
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
#ifndef Hadrons_MContraction_A2APixPi_hpp_
#define Hadrons_MContraction_A2APixPi_hpp_

#include <Hadrons/Global.hpp>
#include <Hadrons/Module.hpp>
#include <Hadrons/ModuleFactory.hpp>
#include <Hadrons/A2AMatrix.hpp>
#include <Grid/algorithms/blas/A2AModeSum.h>
#include <iomanip>
#include <numeric>

BEGIN_HADRONS_NAMESPACE

/******************************************************************************
 *  Two-pion products of the meson fields of a LoadDistributedA2AMesonField
 *  object mes (rows dense W, cols expanded V), for every field pi_p in it,
 *  every Delta of deltas and every time t:
 *
 *      p_dR<Delta>  M[t] = pi_p(t)         pi_-p(t + Delta)
 *      p_dL<Delta>  M[t] = pi_p(t + Delta) pi_-p(t)
 *
 *  p is the momentum of the ioname <gamma>_px_py_pz, written as PyXmlGen's
 *  mom_tag (p001, p00m1); pi_-p must be in mes too. A product is labelled
 *  by the earlier pion time t and has the left pion's rows and the right
 *  pion's columns, as A2AMesonFieldProductJH with deltaL, deltaR.
 *
 *  The result is an A2ADistributedMatrix holding every product once. A
 *  product is owned by the owner of its right factor pi_-p, which fetches
 *  the left factor cut to the columns meeting its dense W (low modes and
 *  the high block at the right factor's time), so every pion slice stays
 *  where it was loaded. The 2*nDelta products sharing a right factor are
 *  one A2AMatrixProduct GEMM.
 *
 *  With output set, each owner also writes its products in timeSliceIO
 *  layout, <output>.<traj>/<name>.tNNNN.h5 with dataset <name>.
 ******************************************************************************/
BEGIN_MODULE_NAMESPACE(MContraction)

class A2APixPiPar: Serializable
{
public:
    GRID_SERIALIZABLE_CLASS_MEMBERS(A2APixPiPar,
                                    std::string, mes,
                                    std::string, deltas,
                                    std::string, output);
};

class A2APixPiMetadata: Serializable
{
public:
    GRID_SERIALIZABLE_CLASS_MEMBERS(A2APixPiMetadata,
                                    std::string,  left,
                                    std::string,  right,
                                    unsigned int, deltaL,
                                    unsigned int, deltaR,
                                    unsigned int, nLow,
                                    unsigned int, nHit);
};

template <typename FImpl>
class TA2APixPi: public Module<A2APixPiPar>
{
public:
    FERM_TYPE_ALIASES(FImpl, );
    // An ioname <gamma>_px_py_pz split into its gamma and momentum.
    struct Momentum
    {
        std::string        gamma;
        std::array<int, 3> p;
    };
public:
    // constructor
    TA2APixPi(const std::string name);
    // destructor
    virtual ~TA2APixPi(void) {};
    // dependency relation
    virtual std::vector<std::string> getInput(void);
    virtual std::vector<std::string> getOutput(void);
    // setup
    virtual void setup(void);
    // execution
    virtual void execute(void);
private:
    static Momentum    parseMomentum(const std::string &ioname);
    static std::string momentumTag(const std::array<int, 3> &p);
    // product of left field n at Delta index d, order o (0: dR, 1: dL)
    unsigned int product(const unsigned int n, const unsigned int d,
                         const unsigned int o) const;
private:
    std::vector<unsigned int> deltas_, partner_;
};

MODULE_REGISTER_TMP(A2APixPi, TA2APixPi<FIMPL>, MContraction);

/******************************************************************************
 *                         TA2APixPi implementation                           *
 ******************************************************************************/
// constructor /////////////////////////////////////////////////////////////////
template <typename FImpl>
TA2APixPi<FImpl>::TA2APixPi(const std::string name)
: Module<A2APixPiPar>(name)
{}

// dependencies/products ///////////////////////////////////////////////////////
template <typename FImpl>
std::vector<std::string> TA2APixPi<FImpl>::getInput(void)
{
    std::vector<std::string> in = {par().mes};

    return in;
}

template <typename FImpl>
std::vector<std::string> TA2APixPi<FImpl>::getOutput(void)
{
    std::vector<std::string> out = {getName()};

    return out;
}

// names ///////////////////////////////////////////////////////////////////////
template <typename FImpl>
typename TA2APixPi<FImpl>::Momentum TA2APixPi<FImpl>::parseMomentum(const std::string &ioname)
{
    std::vector<std::string> tok;
    std::stringstream        ss(ioname);
    std::string              s;
    Momentum                 m;

    while (std::getline(ss, s, '_')) tok.push_back(s);
    if (tok.size() < 4)
    {
        HADRONS_ERROR(Argument, "ioname '" + ioname + "' is not <gamma>_px_py_pz");
    }
    for (unsigned int mu = 0; mu < 3; ++mu)
    {
        m.p[mu] = std::stoi(tok[tok.size() - 3 + mu]);
    }
    m.gamma = ioname.substr(0, ioname.size() - tok[tok.size() - 3].size()
                               - tok[tok.size() - 2].size()
                               - tok[tok.size() - 1].size() - 3);

    return m;
}

template <typename FImpl>
std::string TA2APixPi<FImpl>::momentumTag(const std::array<int, 3> &p)
{
    std::string tag = "p";

    for (int c: p) tag += ((c < 0) ? "m" : "") + std::to_string(std::abs(c));

    return tag;
}

template <typename FImpl>
unsigned int TA2APixPi<FImpl>::product(const unsigned int n, const unsigned int d,
                                       const unsigned int o) const
{
    return (n*deltas_.size() + d)*2 + o;
}

// setup ///////////////////////////////////////////////////////////////////////
template <typename FImpl>
void TA2APixPi<FImpl>::setup(void)
{
    auto                  &pi    = envGet(A2ADistributedMatrix<ComplexD>, par().mes);
    const auto            &names = pi.getNames();
    const unsigned int    nt     = pi.getNt();
    std::vector<Momentum> mom;

    deltas_ = strToVec<unsigned int>(par().deltas);
    if (deltas_.empty())
    {
        HADRONS_ERROR(Size, "deltas is empty");
    }
    for (auto delta: deltas_)
    {
        if (delta >= nt)
        {
            HADRONS_ERROR(Range, "Delta " + std::to_string(delta) + " >= nt");
        }
    }

    // pi_-p of every pi_p, with the same gamma
    for (auto &n: names) mom.push_back(parseMomentum(n));
    partner_.assign(names.size(), names.size());
    for (unsigned int n = 0; n < names.size(); ++n)
    for (unsigned int m = 0; m < names.size(); ++m)
    {
        if ((mom[m].gamma == mom[n].gamma) and (mom[m].p[0] == -mom[n].p[0])
            and (mom[m].p[1] == -mom[n].p[1]) and (mom[m].p[2] == -mom[n].p[2]))
        {
            partner_[n] = m;
        }
    }
    for (unsigned int n = 0; n < names.size(); ++n)
    {
        if (partner_[n] == names.size())
        {
            HADRONS_ERROR(Definition, "'" + par().mes + "' has no -p partner of '"
                          + names[n] + "'");
        }
    }

    // products, each owned by the owner of its right factor pi_-p, rows at
    // the left factor's time
    std::vector<std::string>  prodNames(names.size()*deltas_.size()*2);
    std::vector<int>          owner(prodNames.size()*nt);
    std::vector<unsigned int> rowTime(prodNames.size());

    for (unsigned int n = 0; n < names.size(); ++n)
    for (unsigned int d = 0; d < deltas_.size(); ++d)
    for (unsigned int o = 0; o < 2; ++o)
    {
        const unsigned int i = product(n, d, o);

        prodNames[i] = momentumTag(mom[n].p) + "_d" + ((o == 0) ? "R" : "L")
                       + std::to_string(deltas_[d]);
        rowTime[i]   = (o == 0) ? 0 : deltas_[d];
        for (unsigned int t = 0; t < nt; ++t)
        {
            owner[i*nt + t] = pi.owner(partner_[n], (o == 0) ? (t + deltas_[d]) % nt : t);
        }
    }
    envCreate(A2ADistributedMatrix<ComplexD>, getName(), 1, envGetGrid(FermionField),
              prodNames, owner, rowTime);
}

// execution ///////////////////////////////////////////////////////////////////
template <typename FImpl>
void TA2APixPi<FImpl>::execute(void)
{
    const auto         &pi   = envGet(A2ADistributedMatrix<ComplexD>, par().mes);
    auto               &prod = envGet(A2ADistributedMatrix<ComplexD>, getName());
    GridBase           *grid = envGetGrid(FermionField);
    const unsigned int nsc   = Ns*Nc;
    const unsigned int nt    = pi.getNt(), nW = pi.getNi(), nV = pi.getNj();
    const unsigned int nD    = deltas_.size();

    // |V| - |W| = nHit*nsc*(nt - 1) fixes nHit, then the low count.
    if ((nV <= nW) or ((nV - nW) % (nsc*(nt - 1)) != 0))
    {
        HADRONS_ERROR(Size, "'" + par().mes + "' is not dense W x expanded V");
    }

    const unsigned int nHit = (nV - nW)/(nsc*(nt - 1)), nLow = nW - nHit*nsc;

    LOG(Message) << "Two-pion products of '" << par().mes << "': " << pi.getNName()
                 << " field(s), Deltas " << par().deltas << ", nLow = " << nLow
                 << ", nHit = " << nHit << std::endl;
    prod.resize(nW, nV);

    // Left cuts of every local right factor pi_m(tR), in product order
    // s = 2d + o: dR(q, tR - Delta) has left pi_q(tR - Delta), dL(q, tR)
    // has left pi_q(tR + Delta), q = -m, both cut to the columns meeting
    // W at tR.
    std::vector<typename A2ADistributedMatrix<ComplexD>::Request> want;
    std::vector<A2AMatrix<ComplexD>>                              cut;

    startTimer("Fetch");
    for (unsigned int m = 0; m < pi.getNName(); ++m)
    for (unsigned int tR = 0; tR < nt; ++tR)
    {
        if (!pi.isLocal(m, tR)) continue;

        std::vector<unsigned int> cols(nLow);

        std::iota(cols.begin(), cols.end(), 0);
        for (unsigned int h = 0; h < nHit; ++h)
        for (unsigned int sc = 0; sc < nsc; ++sc)
        {
            cols.push_back(nLow + (h*nt + tR)*nsc + sc);
        }
        for (unsigned int d = 0; d < nD; ++d)
        {
            want.push_back({partner_[m], (tR + nt - deltas_[d]) % nt, cols});
            want.push_back({partner_[m], (tR + deltas_[d]) % nt, cols});
        }
    }
    pi.fetch(cut, want);
    stopTimer("Fetch");

    A2AMatrixProduct<ComplexD> mp;
    unsigned int               k = 0;
    double                     flops = 0.;

    startTimer("Products");
    mp.Allocate(nW, nV, 2*nD);
    for (unsigned int m = 0; m < pi.getNName(); ++m)
    for (unsigned int tR = 0; tR < nt; ++tR)
    {
        if (!pi.isLocal(m, tR)) continue;

        mp.PackRight(pi(m, tR).data());
        for (unsigned int s = 0; s < 2*nD; ++s) mp.PackLeft(s, cut[k + s].data());
        mp.Multiply();
        for (unsigned int d = 0; d < nD; ++d)
        {
            mp.Unpack(2*d, prod(product(partner_[m], d, 0), (tR + nt - deltas_[d]) % nt).data());
            mp.Unpack(2*d + 1, prod(product(partner_[m], d, 1), tR).data());
        }
        flops += mp.Flops();
        k     += 2*nD;
    }
    mp.Deallocate();
    stopTimer("Products");
    cut.clear();
    LOG(Message) << "Products: " << k/(2*nD) << " right factor(s) on this rank, "
                 << flops/getDTimer("Products")*1.0e-3 << " Gflop/s" << std::endl;

    if (!par().output.empty())
    {
        const auto        &prodNames = prod.getNames();
        const std::string dir = par().output + "." + std::to_string(vm().getTrajectory());
        auto filename = [&dir, &prodNames](const unsigned int i, const unsigned int t)
        {
            std::stringstream ss;

            ss << dir << "/" << prodNames[i] << ".t" << std::setfill('0')
               << std::setw(4) << t << ".h5";

            return ss.str();
        };

        startTimer("Write");
        makeFileDir(filename(0, 0), grid);
        for (unsigned int n = 0; n < pi.getNName(); ++n)
        for (unsigned int d = 0; d < nD; ++d)
        for (unsigned int o = 0; o < 2; ++o)
        for (unsigned int t = 0; t < nt; ++t)
        {
            const unsigned int i = product(n, d, o);

            if (!prod.isLocal(i, t)) continue;

            A2APixPiMetadata                  md;
            A2AMatrix<HADRONS_A2AM_IO_TYPE>   buf = prod(i, t).template cast<HADRONS_A2AM_IO_TYPE>();
            A2AMatrixIo<HADRONS_A2AM_IO_TYPE> io(filename(i, t), prodNames[i], 1, nW, nV);

            md.left   = pi.getNames()[n];
            md.right  = pi.getNames()[partner_[n]];
            md.deltaL = (o == 0) ? 0 : deltas_[d];
            md.deltaR = (o == 0) ? deltas_[d] : 0;
            md.nLow   = nLow;
            md.nHit   = nHit;
            io.initFile(md, nW);
            io.saveBlock(buf.data(), 0, 0, nW, nV);
        }
        grid->Barrier();
        stopTimer("Write");
    }
}

END_MODULE_NAMESPACE

END_HADRONS_NAMESPACE

#endif // Hadrons_MContraction_A2APixPi_hpp_
