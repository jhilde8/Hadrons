/*
 * A2AMatrix.hpp, part of Hadrons (https://github.com/aportelli/Hadrons)
 *
 * Copyright (C) 2015 - 2023
 *
 * Author: Antonin Portelli <antonin.portelli@me.com>
 * Author: Fionn O hOgain <fionn.o.hogain@ed.ac.uk>
 * Author: Peter Boyle <paboyle@ph.ed.ac.uk>
 * Author: fionnoh <fionnoh@gmail.com>
 * Author: nelsonlachini <nelsonlachini@gmail.com>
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
#ifndef A2A_Matrix_hpp_
#define A2A_Matrix_hpp_

#include <Hadrons/Global.hpp>
#include <Hadrons/TimerArray.hpp>
#include <Grid/Eigen/unsupported/CXX11/Tensor>
#ifdef USE_MKL
#include "mkl.h"
#include "mkl_cblas.h"
#endif

#ifndef HADRONS_A2AM_NAME 
#define HADRONS_A2AM_NAME "a2aMatrix"
#endif

#ifndef HADRONS_A2AM_IO_TYPE
#define HADRONS_A2AM_IO_TYPE ComplexF
#endif

#ifndef DISTIL_NT_CHUNK_SIZE
#define DISTIL_NT_CHUNK_SIZE 1
#endif

#define HADRONS_A2AM_PARALLEL_IO

BEGIN_HADRONS_NAMESPACE

// general A2A matrix set based on Eigen tensors and Grid-allocated memory
// Dimensions:
//   0 - ext - external field (momentum, EM field, ...)
//   1 - str - spin-color structure
//   2 - t   - timeslice
//   3 - i   - left  A2A mode index
//   4 - j   - right A2A mode index
template <typename T>
using A2AMatrixSet = Eigen::TensorMap<Eigen::Tensor<T, 5, Eigen::RowMajor>>;

template <typename T>
using A2AMatrix = Eigen::Matrix<T, -1, -1, Eigen::RowMajor>;

template <typename T>
using A2AMatrixTr = Eigen::Matrix<T, -1, -1, Eigen::ColMajor>;

/******************************************************************************
 *             Momenta of meson fields named <gamma>_px_py_pz                 *
 ******************************************************************************/
// The gamma and momentum of a meson-field ioname, as A2AMesonField names
// its outputs (e.g. Gamma5_0_0_-1).
struct A2AMomentumName
{
    std::string        gamma;
    std::array<int, 3> p;
};

inline A2AMomentumName parseMomentumName(const std::string &ioname)
{
    std::vector<std::string> tok;
    std::stringstream        ss(ioname);
    std::string              s;
    A2AMomentumName          m;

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

// For each name, the index of the name with the same gamma and -p; an
// error if one is missing.
inline std::vector<unsigned int> momentumPartners(const std::vector<std::string> &names)
{
    std::vector<A2AMomentumName> mom;
    std::vector<unsigned int>    partner(names.size(), names.size());

    for (auto &n: names) mom.push_back(parseMomentumName(n));
    for (unsigned int n = 0; n < names.size(); ++n)
    for (unsigned int m = 0; m < names.size(); ++m)
    {
        if ((mom[m].gamma == mom[n].gamma) and (mom[m].p[0] == -mom[n].p[0])
            and (mom[m].p[1] == -mom[n].p[1]) and (mom[m].p[2] == -mom[n].p[2]))
        {
            partner[n] = m;
        }
    }
    for (unsigned int n = 0; n < names.size(); ++n)
    {
        if (partner[n] == names.size())
        {
            HADRONS_ERROR(Definition, "no -p partner of '" + names[n] + "'");
        }
    }

    return partner;
}

// The two-pion state pi_p(t1) pi_-p(t1 + delta) (order 0, dR) or
// pi_p(t1 + delta) pi_-p(t1) (order 1, dL), labelled by the earlier pion
// time t1: p001_dR6, pm100_dL8.
inline std::string pionPairName(const std::array<int, 3> &p, const unsigned int order,
                                const unsigned int delta)
{
    std::string tag = "p";

    for (int c: p) tag += ((c < 0) ? "m" : "") + std::to_string(std::abs(c));

    return tag + "_d" + ((order == 0) ? "R" : "L") + std::to_string(delta);
}

/******************************************************************************
 *                      Abstract class for A2A kernels                        *
 ******************************************************************************/
template <typename T, typename Field>
class A2AKernel
{
public:
    A2AKernel(void) = default;
    virtual ~A2AKernel(void) = default;
    virtual void operator()(A2AMatrixSet<T> &m, const Field *left, const Field *right,
                          const unsigned int orthogDim, double &time) = 0;
    virtual double flops(const unsigned int blockSizei, const unsigned int blockSizej) = 0;
    virtual double bytes(const unsigned int blockSizei, const unsigned int blockSizej) = 0;
};

/******************************************************************************
 *                  Class to handle A2A matrix block HDF5 I/O                 *
 ******************************************************************************/
template <typename T>
class A2AMatrixIo
{
public:
    // constructors
    A2AMatrixIo(void) = default;
    A2AMatrixIo(std::string filename, std::string dataname, 
                const unsigned int nt, const unsigned int ni = 0,
                const unsigned int nj = 0);
    // destructor
    ~A2AMatrixIo(void) = default;
    // access
    unsigned int getNi(void) const;
    unsigned int getNj(void) const;
    unsigned int getNt(void) const;
    size_t       getSize(void) const;
    // file allocation
    template <typename MetadataType>
    void initFile(const MetadataType &d, const unsigned int chunkSize);
    // block I/O
    void saveBlock(const T *data, const unsigned int i, const unsigned int j,
                   const unsigned int blockSizei, const unsigned int blockSizej,
                   std::string datasetName="",
                   std::array<double, 7> *timings = nullptr);
    void saveBlock(const A2AMatrixSet<T> &m, const unsigned int ext, const unsigned int str,
                   const unsigned int i, const unsigned int j);
    void saveBlock(const A2AMatrixSet<T> &m, const unsigned int ext, const unsigned int str,
                   const unsigned int i, const unsigned int j,
                   std::array<double, 7> *timings);
    //distillation overloads and new methods
    template <typename MetadataType>
    void initFile(const MetadataType &d);
    void createDilutionBlock(std::string datasetName, const unsigned int chunkSize, const std::vector<unsigned int> timeSlices);
    void saveBlock(const A2AMatrixSet<T> &m,
                               const unsigned int ext, const unsigned int str,
                               const unsigned int i, const unsigned int j, std::string datasetName,
                               const std::vector<unsigned int> timeSlices, const unsigned int chunkSize);
    void saveBlock(const A2AMatrixSet<T> &m, const unsigned int ext, const unsigned int str,
                   const unsigned int i, const unsigned int j,
                   std::string datasetName);
    template <template <class> class Vec, typename VecT>
    void load(Vec<VecT> &v, double *tRead = nullptr, GridBase *grid = nullptr, std::string datasetName="");
    // One timeslice from a file that holds exactly one, as written under
    // A2AMesonField's timeSliceIO layout, read by the calling rank alone (no
    // communication). load() always fills [0, nt_) of its container and so
    // cannot place a slice at an arbitrary index. A2ADistributedMatrix::load
    // spreads these reads over ranks.
    void readSlice(A2AMatrix<T> &m, std::string datasetName="");
    // readSlice on the boss, broadcast over grid if given.
    template <typename MatType>
    void loadSlice(MatType &m, double *tRead = nullptr, GridBase *grid = nullptr, std::string datasetName="");
private:
    std::string  filename_{""}, dataname_{""};
    unsigned int nt_{0}, ni_{0}, nj_{0};
};

/******************************************************************************
 *             Meson-field timeslices distributed over the ranks              *
 ******************************************************************************/
// One copy of the meson fields names[n] at every global time, slice (n, t)
// held by exactly one rank of grid. The default owner of (n, t) is a rank of
// the t-group (the ranks sharing a time coordinate) whose local extent holds
// t, the group's lt*nName slices spread over its nodes (A2AMatrixReaders);
// an explicit owner table replaces this rule. All slices have the same
// ni x nj, set by load or resize.
//
// The rows of slice (n, t) sit at time t + rowTime[n] (0 unless given): a
// product of two slices labelled by its right factor's time, as A2APixPi's
// dL, has its rows at the left factor's time.
struct A2AMatrixLoadTimings;

template <typename T>
class A2ADistributedMatrix
{
public:
    // A cut one rank wants: all rows of slice (n, t), columns cols in order.
    struct Request
    {
        unsigned int              n, t;
        std::vector<unsigned int> cols;
    };
public:
    // constructor
    A2ADistributedMatrix(GridBase *grid, const std::vector<std::string> &names,
                         const std::vector<int> &owner = {},
                         const std::vector<unsigned int> &rowTime = {});
    // destructor
    ~A2ADistributedMatrix(void) = default;
    // access
    unsigned int                     getNName(void) const;
    const std::vector<std::string>  &getNames(void) const;
    const std::vector<unsigned int> &getRowTimes(void) const;
    unsigned int                     getNt(void) const;
    unsigned int                     getNi(void) const;
    unsigned int                     getNj(void) const;
    int                 owner(const unsigned int n, const unsigned int t) const;
    bool                isLocal(const unsigned int n, const unsigned int t) const;
    A2AMatrix<T> &      operator()(const unsigned int n, const unsigned int t);
    const A2AMatrix<T> &operator()(const unsigned int n, const unsigned int t) const;
    // Sets ni x nj and sizes every local slice to it.
    void resize(const unsigned int ni, const unsigned int nj);
    // Owners read their slices from io[n*nt + t] (A2AMatrixIo::readSlice)
    // and cast them to T; sets ni x nj, which must agree over all slices.
    template <typename TIo>
    void load(std::vector<A2AMatrixIo<TIo>> &io, A2AMatrixLoadTimings *timings = nullptr);
    // Collective over grid: out[k] is the cut want[k], ni x want[k].cols.
    // The requests reach the owners first, so no rank needs to know who
    // wants its slices; owners cut and reply with AllToAllV.
    void fetch(std::vector<A2AMatrix<T>> &out, const std::vector<Request> &want) const;
    // Collective over grid: every rank of comm passes the same want and
    // receives every cut. Each cut is fetched by one rank of comm
    // (A2AMatrixReaders) and broadcast within comm, so it crosses the
    // network to comm once rather than once per rank.
    void fetch(std::vector<A2AMatrix<T>> &out, const std::vector<Request> &want,
               CartesianCommunicator *comm) const;
private:
    unsigned int index(const unsigned int n, const unsigned int t) const;
private:
    GridBase                  *grid_;
    std::vector<std::string>  names_;
    unsigned int              nName_, nt_, ni_{0}, nj_{0};
    std::vector<int>          owner_;
    std::vector<unsigned int> rowTime_;
    std::vector<A2AMatrix<T>> slice_;
};

/******************************************************************************
 *                  Wrapper for A2A matrix block computation                  *
 ******************************************************************************/
template <typename T, typename Field, typename MetadataType, typename TIo = T>
class A2AMatrixBlockComputation
{
private:
    struct IoHelper
    {
        A2AMatrixIo<TIo> io;
        MetadataType     md;
        unsigned int     e, s, i, j;
    };
    typedef std::function<std::string(const unsigned int, const unsigned int)>  FilenameFn;
    typedef std::function<MetadataType(const unsigned int, const unsigned int)> MetadataFn;
public:
    // constructor
    A2AMatrixBlockComputation(GridBase *grid,
                              const unsigned int orthogDim,
                              const unsigned int next,
                              const unsigned int nstr,
                              const unsigned int blockSize,
                              const unsigned int cacheBlockSize,
                              TimerArray *tArray = nullptr);
    // execution
    void execute(const std::vector<Field> &left, 
                 const std::vector<Field> &right,
                 A2AKernel<T, Field> &kernel,
                 const FilenameFn &ionameFn,
                 const FilenameFn &filenameFn,
                 const MetadataFn &metadataFn);
private:
    // I/O handler
    void saveBlock(const A2AMatrixSet<TIo> &m, IoHelper &h);
private:
    TimerArray            *tArray_;
    GridBase              *grid_;
    unsigned int          orthogDim_, nt_, next_, nstr_, blockSize_, cacheBlockSize_;
    Vector<T>             mCache_;
    Vector<TIo>           mBuf_;
    std::vector<IoHelper> nodeIo_;
};

/******************************************************************************
 *                   Dense-W mode index layout of one flavour                 *
 ******************************************************************************/
// A meson field built against a dense (combined) W leg is rectangular: its row
// index is a compact W slot and its column index a fully expanded mode. The
// two conventions share the low modes and differ above them,
//
//     dense slot    d = nLow + h*nSc + sc            nLow + nHit*nSc
//     expanded mode e = nLow + (h*nt + t)*nSc + sc   nLow + nHit*nt*nSc
//
// with h the hit, sc the spin-colour slot and t the dilution timeslice of the
// W vector behind the slot. A time-diluted W is supported on one timeslice
// only, so every expanded mode whose t differs from the slice the meson field
// was taken at multiplies to zero. The dense form stores exactly the surviving
// slots and the expanded partner is reconstructed from the slice index rather
// than kept on disk.
//
// The layout belongs to a flavour, not to a matrix: the light and strange mode
// spaces differ in nLow, and a field such as mf_sl carries one on each axis.
// A contraction therefore names one mode space per summed index.
struct A2AModeSpace
{
    std::size_t nLow{0};
    std::size_t nSc{0};
    std::size_t nt{0};
    std::size_t nHit{0};

    std::size_t denseSize(void) const
    {
        return nLow + nHit*nSc;
    }

    std::size_t expandedSize(void) const
    {
        return nLow + nHit*nt*nSc;
    }

    // Expanded partner of dense slot d, for a field taken at timeslice t.
    // The identity below nLow, so low modes need no separate code path.
    std::size_t expand(const std::size_t d, const std::size_t t) const
    {
        if (d < nLow)
        {
            return d;
        }

        const std::size_t h  = (d - nLow)/nSc;
        const std::size_t sc = (d - nLow)%nSc;

        return nLow + (h*nt + t)*nSc + sc;
    }
};

/******************************************************************************
 *                       A2A matrix contraction kernels                       *
 ******************************************************************************/
class A2AContraction
{
public:
    // accTrMul(acc, a, b): acc += tr(a*b)
    template <typename C, typename MatLeft, typename MatRight>
    static inline void accTrMul(C &acc, const MatLeft &a, const MatRight &b)
    {
        const int RowMajor = Eigen::RowMajor;
        const int ColMajor = Eigen::ColMajor;
        if ((MatLeft::Options  == RowMajor) and
            (MatRight::Options == ColMajor))
        {
  	  thread_for(r,a.rows(),
            {
                C tmp;
#ifdef USE_MKL
                dotuRow(tmp, r, a, b);
#else
                tmp = a.row(r).conjugate().dot(b.col(r));
#endif
                thread_critical
                {
                    acc += tmp;
                }
            });
        }
        else
	  {
            thread_for(c,a.cols(),
            {
                C tmp;
#ifdef USE_MKL 
                dotuCol(tmp, c, a, b);
#else
                tmp = a.col(c).conjugate().dot(b.row(c));
#endif
                thread_critical
                {
                    acc += tmp;
                }
            });
        }
    }

    template <typename MatLeft, typename MatRight>
    static inline double accTrMulFlops(const MatLeft &a, const MatRight &b)
    {
        double n = a.rows()*a.cols();

        return 8.*n;
    }

    // accTrMulDense(acc, a, ta, b, tb, spaceI, spaceJ): acc += tr(a*b) for two
    // meson fields with dense W rows and expanded columns, taken at timeslices
    // ta and tb. spaceI describes a's rows and spaceJ b's rows; the two differ
    // whenever the W legs are different flavours, as in the kaon. A
    // time-diluted W is supported on one timeslice, so in the expanded trace
    // every term dies except those whose row indices are the images of the
    // dense ranges under expand(., ta) and expand(., tb) -- which is exactly
    // what the dense form stores. Summing i and j over the dense ranges
    // therefore visits each surviving term once. Only the row axes shrink: the
    // columns are stored expanded and are reached through the time of the
    // other factor, a's with tb and b's with ta.
    template <typename C, typename MatLeft, typename MatRight>
    static inline void accTrMulDense(C &acc,
                                     const MatLeft &a, const std::size_t ta,
                                     const MatRight &b, const std::size_t tb,
                                     const A2AModeSpace &spaceI,
                                     const A2AModeSpace &spaceJ)
    {
        const std::size_t nI    = spaceI.denseSize();
        const std::size_t nJ    = spaceJ.denseSize();
        const std::size_t nIexp = spaceI.expandedSize();
        const std::size_t nJexp = spaceJ.expandedSize();
        const std::size_t nLowJ = spaceJ.nLow;

        // Eigen's bounds assertions compile out under NDEBUG, so a mode space
        // disagreeing with the data would read out of bounds in silence.
        if (((std::size_t)a.rows() != nI) or ((std::size_t)a.cols() != nJexp)
            or ((std::size_t)b.rows() != nJ)
            or ((std::size_t)b.cols() != nIexp))
        {
            HADRONS_ERROR(Size, "dense trace operands do not match the mode "
                "spaces (got " + std::to_string(a.rows()) + "x"
                + std::to_string(a.cols()) + " and "
                + std::to_string(b.rows()) + "x" + std::to_string(b.cols())
                + ", expected " + std::to_string(nI) + "x"
                + std::to_string(nJexp) + " and " + std::to_string(nJ) + "x"
                + std::to_string(nIexp) + ")");
        }

        std::vector<std::size_t> colA(nJ), colB(nI);

        // Built once, so no integer division reaches the mode sums.
        for (std::size_t j = 0; j < nJ; ++j)
        {
            colA[j] = spaceJ.expand(j, tb);
        }
        for (std::size_t i = 0; i < nI; ++i)
        {
            colB[i] = spaceI.expand(i, ta);
        }
        thread_for(i, nI,
        {
            const std::size_t ci  = colB[i];
            C                 tmp = 0.;

            // Low modes carry no dilution, so both sides run contiguously.
            if (nLowJ > 0)
            {
                tmp += a.row(i).head(nLowJ).conjugate()
                        .dot(b.col(ci).head(nLowJ));
            }
            for (std::size_t j = nLowJ; j < nJ; ++j)
            {
                tmp += a(i, colA[j])*b(j, ci);
            }
            thread_critical
            {
                acc += tmp;
            }
        });
    }

    static inline double accTrMulDenseFlops(const A2AModeSpace &spaceI,
                                            const A2AModeSpace &spaceJ)
    {
        double n = (double)spaceI.denseSize()*(double)spaceJ.denseSize();

        return 8.*n;
    }

    // accTrDense(acc, a, ta, space): acc += tr(a) for a single meson field with
    // dense W rows and expanded columns, taken at timeslice ta.
    //
    // In the expanded picture tr(A) = sum_I A(I,I), and A(I,.) vanishes unless
    // I is low or its dilution timeslice is ta -- so the diagonal collapses to
    // one pass over the dense range, reading the column each dense row expands
    // to. Both axes are the SAME mode space here: a trace only means anything
    // for a field whose two legs are one flavour, and the shape check is what
    // rejects a mixed field such as mf_sl.
    template <typename C, typename Mat>
    static inline void accTrDense(C &acc, const Mat &a, const std::size_t ta,
                                  const A2AModeSpace &space)
    {
        const std::size_t nd = space.denseSize();
        const std::size_t ne = space.expandedSize();

        if (((std::size_t)a.rows() != nd) or ((std::size_t)a.cols() != ne))
        {
            HADRONS_ERROR(Size, "dense trace operand does not match the mode "
                "space (got " + std::to_string(a.rows()) + "x"
                + std::to_string(a.cols()) + ", expected " + std::to_string(nd)
                + "x" + std::to_string(ne) + ")");
        }

        C tmp = 0.;

        // A couple of thousand terms: a threaded accumulation would spend more
        // in its critical section than the loop costs.
        for (std::size_t i = 0; i < nd; ++i)
        {
            tmp += a(i, space.expand(i, ta));
        }
        acc += tmp;
    }

    // mul(res, a, b): res = a*b
#ifdef USE_MKL
    template <template <class, int...> class Mat, int... Opts>
    static inline void mul(Mat<ComplexD, Opts...> &res, 
                           const Mat<ComplexD, Opts...> &a, 
                           const Mat<ComplexD, Opts...> &b)
    {
        static const ComplexD one(1., 0.), zero(0., 0.);
        const int RowMajor = Eigen::RowMajor;
        const int ColMajor = Eigen::ColMajor;

        if ((res.rows() != a.rows()) or (res.cols() != b.cols()))
        {
            res.resize(a.rows(), b.cols());
        }
        if (Mat<ComplexD, Opts...>::Options == RowMajor)
        {
            cblas_zgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, a.rows(), b.cols(),
                        a.cols(), &one, a.data(), a.cols(), b.data(), b.cols(), &zero,
                        res.data(), res.cols());
        }
        else if (Mat<ComplexD, Opts...>::Options == ColMajor)
        {
            cblas_zgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, a.rows(), b.cols(),
                        a.cols(), &one, a.data(), a.rows(), b.data(), b.rows(), &zero,
                        res.data(), res.rows());
        }
    }

    template <template <class, int...> class Mat, int... Opts>
    static inline void mul(Mat<ComplexF, Opts...> &res, 
                           const Mat<ComplexF, Opts...> &a, 
                           const Mat<ComplexF, Opts...> &b)
    {
        static const ComplexF one(1., 0.), zero(0., 0.);
        const int RowMajor = Eigen::RowMajor;
        const int ColMajor = Eigen::ColMajor;

        if ((res.rows() != a.rows()) or (res.cols() != b.cols()))
        {
            res.resize(a.rows(), b.cols());
        }
        if (Mat<ComplexF, Opts...>::Options == RowMajor)
        {
            cblas_cgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, a.rows(), b.cols(),
                        a.cols(), &one, a.data(), a.cols(), b.data(), b.cols(), &zero,
                        res.data(), res.cols());
        }
        else if (Mat<ComplexF, Opts...>::Options == ColMajor)
        {
            cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, a.rows(), b.cols(),
                        a.cols(), &one, a.data(), a.rows(), b.data(), b.rows(), &zero,
                        res.data(), res.rows());
        }
    }
#else
    template <typename Mat>
    static inline void mul(Mat &res, const Mat &a, const Mat &b)
    {
        res = a*b;
    }
#endif
    template <typename Mat>
    static inline double mulFlops(const Mat &a, const Mat &b)
    {
        double nr = a.rows(), nc = a.cols();

        return nr*nr*(6.*nc + 2.*(nc - 1.));
    }
private:
    template <typename C, typename MatLeft, typename MatRight>
    static inline void makeDotRowPt(C * &aPt, unsigned int &aInc, C * &bPt, 
                                    unsigned int &bInc, const unsigned int aRow, 
                                    const MatLeft &a, const MatRight &b)
    {
        const int RowMajor = Eigen::RowMajor;
        const int ColMajor = Eigen::ColMajor;

        if (MatLeft::Options == RowMajor)
        {
            aPt  = a.data() + aRow*a.cols();
            aInc = 1;
        }
        else if (MatLeft::Options == ColMajor)
        {
            aPt  = a.data() + aRow;
            aInc = a.rows();
        }
        if (MatRight::Options == RowMajor)
        {
            bPt  = b.data() + aRow;
            bInc = b.cols();
        }
        else if (MatRight::Options == ColMajor)
        {
            bPt  = b.data() + aRow*b.rows();
            bInc = 1;
        }
    }

#ifdef USE_MKL
    template <typename C, typename MatLeft, typename MatRight>
    static inline void makeDotColPt(C * &aPt, unsigned int &aInc, C * &bPt, 
                                    unsigned int &bInc, const unsigned int aCol, 
                                    const MatLeft &a, const MatRight &b)
    {
        const int RowMajor = Eigen::RowMajor;
        const int ColMajor = Eigen::ColMajor;
        if (MatLeft::Options == RowMajor)
        {
            aPt  = a.data() + aCol;
            aInc = a.cols();
        }
        else if (MatLeft::Options == ColMajor)
        {
            aPt  = a.data() + aCol*a.rows();
            aInc = 1;
        }
        if (MatRight::Options == RowMajor)
        {
            bPt  = b.data() + aCol*b.cols();
            bInc = 1;
        }
        else if (MatRight::Options == ColMajor)
        {
            bPt  = b.data() + aCol;
            bInc = b.rows();
        }
    }

    template <typename MatLeft, typename MatRight>
    static inline void dotuRow(ComplexF &res, const unsigned int aRow,
                               const MatLeft &a, const MatRight &b)
    {
        const ComplexF *aPt, *bPt;
        unsigned int   aInc, bInc;

        makeDotRowPt(aPt, aInc, bPt, bInc, aRow, a, b);
        cblas_cdotu_sub(a.cols(), aPt, aInc, bPt, bInc, &res);
    }

    template <typename MatLeft, typename MatRight>
    static inline void dotuCol(ComplexF &res, const unsigned int aCol,
                               const MatLeft &a, const MatRight &b)
    {
        const ComplexF *aPt, *bPt;
        unsigned int   aInc, bInc;

        makeDotColPt(aPt, aInc, bPt, bInc, aCol, a, b);
        cblas_cdotu_sub(a.rows(), aPt, aInc, bPt, bInc, &res);
    }

    template <typename MatLeft, typename MatRight>
    static inline void dotuRow(ComplexD &res, const unsigned int aRow,
                               const MatLeft &a, const MatRight &b)
    {
        const ComplexD *aPt, *bPt;
        unsigned int   aInc, bInc;

        makeDotRowPt(aPt, aInc, bPt, bInc, aRow, a, b);
        cblas_zdotu_sub(a.cols(), aPt, aInc, bPt, bInc, &res);
    }

    template <typename MatLeft, typename MatRight>
    static inline void dotuCol(ComplexD &res, const unsigned int aCol,
                               const MatLeft &a, const MatRight &b)
    {
        const ComplexD *aPt, *bPt;
        unsigned int   aInc, bInc;

        makeDotColPt(aPt, aInc, bPt, bInc, aCol, a, b);
        cblas_zdotu_sub(a.rows(), aPt, aInc, bPt, bInc, &res);
    }
#endif
};

/******************************************************************************
 *                     A2AMatrixIo template implementation                    *
 ******************************************************************************/
// constructor /////////////////////////////////////////////////////////////////
template <typename T>
A2AMatrixIo<T>::A2AMatrixIo(std::string filename, std::string dataname, 
                            const unsigned int nt, const unsigned int ni,
                            const unsigned int nj)
: filename_(filename), dataname_(dataname)
, nt_(nt), ni_(ni), nj_(nj)
{}

// access //////////////////////////////////////////////////////////////////////
template <typename T>
unsigned int A2AMatrixIo<T>::getNt(void) const
{
    return nt_;
}

template <typename T>
unsigned int A2AMatrixIo<T>::getNi(void) const
{
    return ni_;
}

template <typename T>
unsigned int A2AMatrixIo<T>::getNj(void) const
{
    return nj_;
}

template <typename T>
size_t A2AMatrixIo<T>::getSize(void) const
{
    return nt_*ni_*nj_*sizeof(T);
}

// file allocation /////////////////////////////////////////////////////////////
template <typename T>
template <typename MetadataType>
void A2AMatrixIo<T>::initFile(const MetadataType &d, const unsigned int chunkSize)
{
#ifdef HAVE_HDF5
    std::vector<hsize_t>    dim = {static_cast<hsize_t>(nt_), 
                                   static_cast<hsize_t>(ni_), 
                                   static_cast<hsize_t>(nj_)},

			    //chunk = {static_cast<hsize_t>(nt_),    
			    chunk = {static_cast<hsize_t>(1),
				     static_cast<hsize_t>(chunkSize),
				     static_cast<hsize_t>(chunkSize)};

    //guarding against the case of ni_,nj_ < chunkSize by setting the chunk size of the small dimension equal to A2A vector index.
    if (ni_ < chunkSize) chunk[1] = ni_; 
    if (nj_ < chunkSize) chunk[2] = nj_; 

    H5NS::DataSpace         dataspace(dim.size(), dim.data());
    H5NS::DataSet           dataset;
    H5NS::DSetCreatPropList plist;
    
    // create empty file just with metadata
    {
        Hdf5Writer writer(filename_);
        write(writer, dataname_, d);
    }

    // create the dataset
    Hdf5Reader reader(filename_, false);

    push(reader, dataname_);
    auto &group = reader.getGroup();
    plist.setChunk(chunk.size(), chunk.data());
    plist.setFletcher32();
    dataset = group.createDataSet(HADRONS_A2AM_NAME, Hdf5Type<T>::type(), dataspace, plist);
#else
    HADRONS_ERROR(Implementation, "all-to-all matrix I/O needs HDF5 library");
#endif
}

//distillation overloads
template <typename T>
template <typename MetadataType>
void A2AMatrixIo<T>::initFile(const MetadataType &d)
{
#ifdef HAVE_HDF5
    Hdf5Writer writer(filename_);
    push(writer, dataname_);    //creates main h5 group
    write(writer, "Metadata", d);
#else
    HADRONS_ERROR(Implementation, "all-to-all matrix I/O needs HDF5 library");
#endif
}

// block I/O ///////////////////////////////////////////////////////////////////
template <typename T>
void A2AMatrixIo<T>::saveBlock(const T *data,
                               const unsigned int i,
                               const unsigned int j,
                               const unsigned int blockSizei,
                               const unsigned int blockSizej,
                               std::string datasetName,
                               std::array<double, 7> *timings)
{
#ifdef HAVE_HDF5
    std::vector<hsize_t> count = {nt_, blockSizei, blockSizej},
                         offset = {0, static_cast<hsize_t>(i),
                                   static_cast<hsize_t>(j)},
                         stride = {1, 1, 1},
                         block  = {1, 1, 1};
    H5NS::DataSpace      memspace(count.size(), count.data());
    double               dt;

    if(datasetName.empty()){
        datasetName = HADRONS_A2AM_NAME;
    }

    // reader, group, dataset and dataspace are scoped to this block so that
    // their destruction (and in particular ~Hdf5Reader's H5Fclose, which is
    // where HDF5 actually flushes/fsyncs to storage) happens at a point we
    // can time, instead of silently at function exit.
    {
        dt = -usecond();
        Hdf5Reader reader(filename_, false);
        dt += usecond();
        if (timings) (*timings)[0] += dt;

        dt = -usecond();
        push(reader, dataname_);
        auto &group = reader.getGroup();
        dt += usecond();
        if (timings) (*timings)[1] += dt;

        dt = -usecond();
        H5NS::DataSet dataset = group.openDataSet(datasetName);
        dt += usecond();
        if (timings) (*timings)[2] += dt;

        dt = -usecond();
        H5NS::DataSpace dataspace = dataset.getSpace();
        dt += usecond();
        if (timings) (*timings)[3] += dt;

        dt = -usecond();
        dataspace.selectHyperslab(H5S_SELECT_SET, count.data(), offset.data(),
                                  stride.data(), block.data());
        dt += usecond();
        if (timings) (*timings)[4] += dt;

        dt = -usecond();
        dataset.write(data, Hdf5Type<T>::type(), memspace, dataspace);
        dt += usecond();
        if (timings) (*timings)[5] += dt;

        // Close the dataset explicitly so no object handle other than
        // reader's own group/file remains open when the block below ends.
        dataset.close();
        dt = -usecond();
    } // reader destructs here: H5Gclose + H5Fclose (flush/fsync)
    dt += usecond();
    if (timings) (*timings)[6] += dt;
#else
    HADRONS_ERROR(Implementation, "all-to-all matrix I/O needs HDF5 library");
#endif
}

template <typename T>
void A2AMatrixIo<T>::saveBlock(const A2AMatrixSet<T> &m,
                               const unsigned int ext, const unsigned int str,
                               const unsigned int i, const unsigned int j)
{
    unsigned int blockSizei = m.dimension(3);
    unsigned int blockSizej = m.dimension(4);
    unsigned int nstr       = m.dimension(1);
    size_t       offset     = (ext*nstr + str)*nt_*blockSizei*blockSizej;

    saveBlock(m.data() + offset, i, j, blockSizei, blockSizej);
}

template <typename T>
void A2AMatrixIo<T>::saveBlock(const A2AMatrixSet<T> &m,
                               const unsigned int ext, const unsigned int str,
                               const unsigned int i, const unsigned int j,
                               std::array<double, 7> *timings)
{
    unsigned int blockSizei = m.dimension(3);
    unsigned int blockSizej = m.dimension(4);
    unsigned int nstr       = m.dimension(1);
    size_t       offset     = (ext*nstr + str)*nt_*blockSizei*blockSizej;

    saveBlock(m.data() + offset, i, j, blockSizei, blockSizej, "", timings);
}

//distillation overloads and new methods
template <typename T>
void A2AMatrixIo<T>::createDilutionBlock(std::string datasetName, const unsigned int chunkSize, const std::vector<unsigned int> timeSlices)
{
#ifdef HAVE_HDF5
    Hdf5Reader           reader(filename_, false);
    H5NS::DataSpace      dataspace;
    H5NS::DataSet        dataset;

    push(reader, dataname_);
    auto &group = reader.getGroup();
    unsigned int ntchunk = (nt_ > DISTIL_NT_CHUNK_SIZE) ? DISTIL_NT_CHUNK_SIZE : nt_;
    
    //creates new dataset with custom name and certain chunk
    std::vector<hsize_t>    dim = {static_cast<hsize_t>(nt_), 
                                static_cast<hsize_t>(ni_), 
                                static_cast<hsize_t>(nj_)},
                            chunk = {static_cast<hsize_t>(ntchunk),
                                static_cast<hsize_t>(chunkSize), 
                                static_cast<hsize_t>(chunkSize)};
    dataspace.setExtentSimple(dim.size(), dim.data());
    H5NS::DSetCreatPropList     plist;
    plist.setChunk(chunk.size(), chunk.data());
    plist.setFletcher32();
    dataset = group.createDataSet(datasetName, Hdf5Type<T>::type(), dataspace, plist);

    //save timeslice metadata
    hsize_t         attrDim = timeSlices.size();
    H5NS::DataSpace attrSpace(1, &attrDim);
    H5NS::Attribute attr = dataset.createAttribute("TimeSlices",  Hdf5Type<unsigned int>::type(), attrSpace);
    attr.write(Hdf5Type<unsigned int>::type(), timeSlices.data());
#else
    HADRONS_ERROR(Implementation, "all-to-all matrix I/O needs HDF5 library");
#endif
}

template <typename T>
void A2AMatrixIo<T>::saveBlock(const A2AMatrixSet<T> &m,
                               const unsigned int ext, const unsigned int str,
                               const unsigned int i, const unsigned int j, std::string datasetName,
                               const std::vector<unsigned int> timeSlices, const unsigned int chunkSize)
{
    unsigned int blockSizei = m.dimension(3);
    unsigned int blockSizej = m.dimension(4);
    unsigned int nstr       = m.dimension(1);
    size_t       offset     = (ext*nstr + str)*nt_*blockSizei*blockSizej;

    createDilutionBlock(datasetName, chunkSize, timeSlices);
    saveBlock(m.data() + offset, i, j, blockSizei, blockSizej, datasetName);
}

template <typename T>
void A2AMatrixIo<T>::saveBlock(const A2AMatrixSet<T> &m,
                               const unsigned int ext, const unsigned int str,
                               const unsigned int i, const unsigned int j, std::string datasetName)
{
    unsigned int blockSizei = m.dimension(3);
    unsigned int blockSizej = m.dimension(4);
    unsigned int nstr       = m.dimension(1);
    size_t       offset     = (ext*nstr + str)*nt_*blockSizei*blockSizej;

    saveBlock(m.data() + offset, i, j, blockSizei, blockSizej, datasetName);
}

template <typename T>
template <template <class> class Vec, typename VecT>
void A2AMatrixIo<T>::load(Vec<VecT> &v, double *tRead, GridBase *grid, std::string datasetName)
{
#ifdef HAVE_HDF5
    std::vector<hsize_t> hdim;
    H5NS::DataSet        dataset;
    H5NS::DataSpace      dataspace;
    H5NS::CompType       datatype;

    if(datasetName.empty()){
        datasetName = HADRONS_A2AM_NAME;
    }

    if (!(grid) || grid->IsBoss())
    {
        Hdf5Reader reader(filename_);
        push(reader, dataname_);
        auto &group = reader.getGroup();
        dataset = group.openDataSet(datasetName);
        datatype = dataset.getCompType();
        dataspace = dataset.getSpace();
        hdim.resize(dataspace.getSimpleExtentNdims());
        dataspace.getSimpleExtentDims(hdim.data());
        if ((nt_ * ni_ * nj_ != 0) and
            ((hdim[0] != nt_) or (hdim[1] != ni_) or (hdim[2] != nj_)))
        {
            HADRONS_ERROR(Size, "all-to-all matrix size mismatch (got "
                + std::to_string(hdim[0]) + "x" + std::to_string(hdim[1]) + "x"
                + std::to_string(hdim[2]) + ", expected "
                + std::to_string(nt_) + "x" + std::to_string(ni_) + "x"
                + std::to_string(nj_));
        }
        else if (ni_*nj_ == 0)
        {
            if (hdim[0] != nt_)
            {
                HADRONS_ERROR(Size, "all-to-all time size mismatch (got "
                    + std::to_string(hdim[0]) + ", expected "
                    + std::to_string(nt_) + ")");
            }
            ni_ = hdim[1];
            nj_ = hdim[2];
        }
    }
    if (grid)
    {
        grid->Broadcast(grid->BossRank(), &ni_, sizeof(unsigned int));
        grid->Broadcast(grid->BossRank(), &nj_, sizeof(unsigned int));
    }

    A2AMatrix<T>         buf(ni_, nj_);
    int broadcastSize =  sizeof(T) * buf.size();
    std::vector<hsize_t> count    = {1, static_cast<hsize_t>(ni_),
                                     static_cast<hsize_t>(nj_)},
                         stride   = {1, 1, 1},
                         block    = {1, 1, 1},
                         memCount = {static_cast<hsize_t>(ni_),
                                     static_cast<hsize_t>(nj_)};
    H5NS::DataSpace      memspace(memCount.size(), memCount.data());

    std::cout << "Loading timeslice";
    std::cout.flush();
    *tRead = 0.;
    for (unsigned int tp1 = nt_; tp1 > 0; --tp1)
    {
        unsigned int         t      = tp1 - 1;
        std::vector<hsize_t> offset = {static_cast<hsize_t>(t), 0, 0};
        
        if (t % 10 == 0)
        {
            std::cout << " " << t;
            std::cout.flush();
        }
        if (!(grid) || grid->IsBoss())
        {
            dataspace.selectHyperslab(H5S_SELECT_SET, count.data(), offset.data(),
                                      stride.data(), block.data());
        }
        if (tRead) *tRead -= usecond();
        if (!(grid) || grid->IsBoss())
        {
            dataset.read(buf.data(), datatype, memspace, dataspace);
        }
        if (grid)
        {
            grid->Broadcast(grid->BossRank(), buf.data(), broadcastSize);
        }
        if (tRead) *tRead += usecond();
        v[t] = buf.template cast<VecT>();
    }
    std::cout << std::endl;
#else
    HADRONS_ERROR(Implementation, "all-to-all matrix I/O needs HDF5 library");
#endif
}

template <typename T>
void A2AMatrixIo<T>::readSlice(A2AMatrix<T> &m, std::string datasetName)
{
#ifdef HAVE_HDF5
    std::vector<hsize_t> hdim;

    if(datasetName.empty()){
        datasetName = HADRONS_A2AM_NAME;
    }

    // Core driver: the whole (one-timeslice) file is read into memory in
    // large sequential reads at open and its chunks are decoded from there,
    // not fetched from Lustre one chunk at a time.
    H5NS::FileAccPropList fapl;
    fapl.setCore(64*1024*1024, false);
    H5NS::H5File    file(filename_, H5F_ACC_RDONLY, H5NS::FileCreatPropList::DEFAULT, fapl);
    H5NS::DataSet   dataset   = file.openGroup(dataname_).openDataSet(datasetName);
    H5NS::CompType  datatype  = dataset.getCompType();
    H5NS::DataSpace dataspace = dataset.getSpace();
    hdim.resize(dataspace.getSimpleExtentNdims());
    dataspace.getSimpleExtentDims(hdim.data());
    if (hdim[0] != 1)
    {
        HADRONS_ERROR(Size, "'" + filename_ + "' holds "
            + std::to_string(hdim[0])
            + " timeslices, expected 1 (not a timeSliceIO file?)");
    }
    if ((ni_*nj_ != 0) and ((hdim[1] != ni_) or (hdim[2] != nj_)))
    {
        HADRONS_ERROR(Size, "all-to-all matrix size mismatch (got "
            + std::to_string(hdim[1]) + "x" + std::to_string(hdim[2])
            + ", expected " + std::to_string(ni_) + "x"
            + std::to_string(nj_) + ")");
    }
    ni_ = hdim[1];
    nj_ = hdim[2];

    std::vector<hsize_t> count    = {1, static_cast<hsize_t>(ni_),
                                     static_cast<hsize_t>(nj_)},
                         offset   = {0, 0, 0},
                         stride   = {1, 1, 1},
                         block    = {1, 1, 1},
                         memCount = {static_cast<hsize_t>(ni_),
                                     static_cast<hsize_t>(nj_)};
    H5NS::DataSpace      memspace(memCount.size(), memCount.data());

    m.resize(ni_, nj_);
    dataspace.selectHyperslab(H5S_SELECT_SET, count.data(), offset.data(),
                              stride.data(), block.data());
    dataset.read(m.data(), datatype, memspace, dataspace);
#else
    HADRONS_ERROR(Implementation, "all-to-all matrix I/O needs HDF5 library");
#endif
}

template <typename T>
template <typename MatType>
void A2AMatrixIo<T>::loadSlice(MatType &m, double *tRead, GridBase *grid, std::string datasetName)
{
    A2AMatrix<T> buf;

    if (tRead) *tRead -= usecond();
    if (!(grid) || grid->IsBoss())
    {
        readSlice(buf, datasetName);
    }
    if (grid)
    {
        grid->Broadcast(grid->BossRank(), &ni_, sizeof(unsigned int));
        grid->Broadcast(grid->BossRank(), &nj_, sizeof(unsigned int));
        buf.resize(ni_, nj_);
        grid->Broadcast(grid->BossRank(), buf.data(), sizeof(T)*buf.size());
    }
    if (tRead) *tRead += usecond();
    m = buf.template cast<typename MatType::Scalar>();
}

/******************************************************************************
 *       Helpers of A2ADistributedMatrix (timeSliceIO loads and cuts)         *
 ******************************************************************************/
// Totals of A2ADistributedMatrix::load on this rank, in microseconds and
// bytes: read and cast of its own slices, total the whole call. files counts
// the slices it read, fileBytes their size on disk and bytes their size in
// memory.
struct A2AMatrixLoadTimings
{
    double   read{0.}, cast{0.}, total{0.};
    uint64_t files{0}, fileBytes{0}, bytes{0};
};

// Reader rank (in comm) of each of nFiles files: round-robin over the nodes
// of comm (file f on node f % nNodes), then over the ranks within a node on
// later passes, so the first nNodes files all land on different nodes.
inline std::vector<int> A2AMatrixReaders(CartesianCommunicator *comm, const unsigned int nFiles)
{
    const int             nRank = comm->ProcessorCount();
    const int             me    = comm->ThisRank();
    std::vector<uint64_t> node(nRank, 0);

    node[me] = GlobalSharedMemory::WorldNode;
    comm->GlobalSumVector(node.data(), nRank);

    std::map<uint64_t, std::vector<int>> ranksOf;
    for (int r = 0; r < nRank; ++r) ranksOf[node[r]].push_back(r);
    std::vector<std::vector<int>> nodes;
    for (auto &n: ranksOf) nodes.push_back(n.second);

    std::vector<int> reader(nFiles);
    for (unsigned int f = 0; f < nFiles; ++f)
    {
        const auto &ranks = nodes[f % nodes.size()];
        reader[f] = ranks[(f / nodes.size()) % ranks.size()];
    }

    return reader;
}

// out (row-major, m.rows() x cols.size()) = the columns cols of m, in order.
template <typename T>
void A2AMatrixCutColumns(T *out, const A2AMatrix<T> &m, const std::vector<unsigned int> &cols)
{
    const size_t nc = cols.size();

    thread_for(i, m.rows(),
    {
        for (size_t j = 0; j < nc; ++j)
        {
            out[i*nc + j] = m(i, cols[j]);
        }
    });
}

/******************************************************************************
 *                A2ADistributedMatrix template implementation                *
 ******************************************************************************/
// constructor /////////////////////////////////////////////////////////////////
template <typename T>
A2ADistributedMatrix<T>::A2ADistributedMatrix(GridBase *grid,
                                              const std::vector<std::string> &names,
                                              const std::vector<int> &owner,
                                              const std::vector<unsigned int> &rowTime)
: grid_(grid), names_(names), nName_(names.size())
, nt_(grid->GlobalDimensions()[grid->Nd() - 1]), owner_(owner), rowTime_(rowTime)
, slice_(nName_*nt_)
{
    if (rowTime_.empty())
    {
        rowTime_.assign(nName_, 0);
    }
    GRID_ASSERT(rowTime_.size() == nName_);
    for (auto dt: rowTime_) GRID_ASSERT(dt < nt_);
    if (owner_.empty())
    {
        const int  nd  = grid_->Nd();
        const int  lt  = grid_->LocalDimensions()[nd - 1];
        const int  tl0 = grid_->LocalStarts()[nd - 1];
        Coordinate procs = grid_->_processors;
        int        tGroupIndex;

        procs[nd - 1] = 1;

        CartesianCommunicator tGroup(procs, *grid_, tGroupIndex);
        const std::vector<int> reader = A2AMatrixReaders(&tGroup, lt*nName_);
        std::vector<uint64_t>  gridRank(tGroup.ProcessorCount(), 0);
        std::vector<uint64_t>  table(nName_*nt_, 0);

        // Group ranks -> grid ranks, then one rank per group fills its times.
        gridRank[tGroup.ThisRank()] = grid_->ThisRank();
        tGroup.GlobalSumVector(gridRank.data(), gridRank.size());
        if (tGroup.ThisRank() == 0)
        {
            for (int tl = 0; tl < lt; ++tl)
            for (unsigned int n = 0; n < nName_; ++n)
            {
                table[index(n, tl0 + tl)] = gridRank[reader[tl*nName_ + n]];
            }
        }
        grid_->GlobalSumVector(table.data(), table.size());
        owner_.assign(table.begin(), table.end());
    }
    GRID_ASSERT(owner_.size() == nName_*nt_);
}

// access //////////////////////////////////////////////////////////////////////
template <typename T>
unsigned int A2ADistributedMatrix<T>::getNName(void) const
{
    return nName_;
}

template <typename T>
const std::vector<std::string> & A2ADistributedMatrix<T>::getNames(void) const
{
    return names_;
}

template <typename T>
const std::vector<unsigned int> & A2ADistributedMatrix<T>::getRowTimes(void) const
{
    return rowTime_;
}

template <typename T>
unsigned int A2ADistributedMatrix<T>::getNt(void) const
{
    return nt_;
}

template <typename T>
unsigned int A2ADistributedMatrix<T>::getNi(void) const
{
    return ni_;
}

template <typename T>
unsigned int A2ADistributedMatrix<T>::getNj(void) const
{
    return nj_;
}

template <typename T>
unsigned int A2ADistributedMatrix<T>::index(const unsigned int n, const unsigned int t) const
{
    return n*nt_ + t;
}

template <typename T>
int A2ADistributedMatrix<T>::owner(const unsigned int n, const unsigned int t) const
{
    return owner_[index(n, t)];
}

template <typename T>
bool A2ADistributedMatrix<T>::isLocal(const unsigned int n, const unsigned int t) const
{
    return (owner(n, t) == grid_->ThisRank());
}

template <typename T>
A2AMatrix<T> & A2ADistributedMatrix<T>::operator()(const unsigned int n, const unsigned int t)
{
    GRID_ASSERT(isLocal(n, t));

    return slice_[index(n, t)];
}

template <typename T>
const A2AMatrix<T> & A2ADistributedMatrix<T>::operator()(const unsigned int n,
                                                          const unsigned int t) const
{
    GRID_ASSERT(isLocal(n, t));

    return slice_[index(n, t)];
}

template <typename T>
void A2ADistributedMatrix<T>::resize(const unsigned int ni, const unsigned int nj)
{
    ni_ = ni;
    nj_ = nj;
    for (unsigned int i = 0; i < slice_.size(); ++i)
    {
        if (owner_[i] == grid_->ThisRank()) slice_[i].resize(ni_, nj_);
    }
}

// I/O /////////////////////////////////////////////////////////////////////////
template <typename T>
template <typename TIo>
void A2ADistributedMatrix<T>::load(std::vector<A2AMatrixIo<TIo>> &io,
                                   A2AMatrixLoadTimings *timings)
{
    const double   t0 = usecond();
    A2AMatrix<TIo> buf;
    RealD          dim[2] = {0., 0.};
    double         t;

    GRID_ASSERT(io.size() == nName_*nt_);
    for (unsigned int n = 0; n < nName_; ++n)
    for (unsigned int s = 0; s < nt_; ++s)
    {
        if (!isLocal(n, s)) continue;

        const unsigned int i = index(n, s);

        t = usecond();
        io[i].readSlice(buf);
        if (timings) timings->read += usecond() - t;
        t = usecond();
        slice_[i] = buf.template cast<T>();
        if (timings)
        {
            timings->cast      += usecond() - t;
            timings->files     += 1;
            timings->fileBytes += io[i].getSize();
            timings->bytes     += sizeof(T)*slice_[i].size();
        }
        dim[0] = slice_[i].rows();
        dim[1] = slice_[i].cols();
    }

    // Every slice must have the dimensions agreed over the grid.
    RealD ni = dim[0], nj = dim[1];

    grid_->GlobalMax(ni);
    grid_->GlobalMax(nj);
    GRID_ASSERT((ni_ == 0) or (ni_ == ni));
    GRID_ASSERT((nj_ == 0) or (nj_ == nj));
    ni_ = ni;
    nj_ = nj;
    for (unsigned int i = 0; i < slice_.size(); ++i)
    {
        if (owner_[i] != grid_->ThisRank()) continue;

        GRID_ASSERT((slice_[i].rows() == ni_) and (slice_[i].cols() == nj_));
    }
    if (timings) timings->total += usecond() - t0;
}

// Two exchanges: the request lists (n, t, ncol, cols...) as uint32 words,
// then the cuts as T words, each owner replying in the order it was asked.
template <typename T>
void A2ADistributedMatrix<T>::fetch(std::vector<A2AMatrix<T>> &out,
                                    const std::vector<Request> &want) const
{
    const int                     nRank = grid_->ProcessorCount();
    std::vector<std::vector<int>> byOwner(nRank);
    std::vector<int>              reqCount(nRank, 0), reqDispl(nRank, 0);
    std::vector<int>              askCount(nRank, 0), askDispl(nRank, 0);
    std::vector<int>              sendCount(nRank, 0), sendDispl(nRank, 0);
    std::vector<int>              recvCount(nRank, 0), recvDispl(nRank, 0);
    std::vector<uint32_t>         req, ask;
    std::vector<T>                send, recv;
    size_t                        size;

    GRID_ASSERT(ni_ > 0);
    for (unsigned int k = 0; k < want.size(); ++k)
    {
        byOwner[owner(want[k].n, want[k].t)].push_back(k);
    }

    // requests, grouped by owner
    for (int r = 0; r < nRank; ++r)
    {
        reqDispl[r] = req.size();
        size        = 0;
        for (int k: byOwner[r])
        {
            req.push_back(want[k].n);
            req.push_back(want[k].t);
            req.push_back(want[k].cols.size());
            req.insert(req.end(), want[k].cols.begin(), want[k].cols.end());
            size += ni_*want[k].cols.size();
        }
        reqCount[r] = req.size() - reqDispl[r];
        recvDispl[r] = (r == 0) ? 0 : recvDispl[r - 1] + recvCount[r - 1];
        GRID_ASSERT(size <= (size_t)std::numeric_limits<int>::max());
        recvCount[r] = size;
    }
    grid_->AllToAll(reqCount.data(), askCount.data(), 1, sizeof(int));
    for (int r = 1; r < nRank; ++r)
    {
        askDispl[r] = askDispl[r - 1] + askCount[r - 1];
    }
    ask.resize(askDispl[nRank - 1] + askCount[nRank - 1]);
    grid_->AllToAllV(req.data(), reqCount, reqDispl, ask.data(), askCount, askDispl,
                     sizeof(uint32_t));

    // cuts of the local slices, in the order asked
    for (int r = 0; r < nRank; ++r)
    {
        sendDispl[r] = send.size();
        for (int p = askDispl[r]; p < askDispl[r] + askCount[r]; p += 3 + ask[p + 2])
        {
            const std::vector<unsigned int> cols(ask.begin() + p + 3,
                                                 ask.begin() + p + 3 + ask[p + 2]);

            size = send.size();
            send.resize(size + ni_*cols.size());
            A2AMatrixCutColumns(send.data() + size, (*this)(ask[p], ask[p + 1]), cols);
        }
        GRID_ASSERT(send.size() <= (size_t)std::numeric_limits<int>::max());
        sendCount[r] = send.size() - sendDispl[r];
    }
    recv.resize(recvDispl[nRank - 1] + recvCount[nRank - 1]);
    grid_->AllToAllV(send.data(), sendCount, sendDispl, recv.data(), recvCount, recvDispl,
                     sizeof(T));

    // unpack, in the order asked
    out.resize(want.size());
    for (int r = 0; r < nRank; ++r)
    {
        size = recvDispl[r];
        for (int k: byOwner[r])
        {
            const unsigned int nc = want[k].cols.size();

            out[k] = Eigen::Map<const A2AMatrix<T>>(recv.data() + size, ni_, nc);
            size  += ni_*nc;
        }
    }
}

template <typename T>
void A2ADistributedMatrix<T>::fetch(std::vector<A2AMatrix<T>> &out,
                                    const std::vector<Request> &want,
                                    CartesianCommunicator *comm) const
{
    const std::vector<int>    fetcher = A2AMatrixReaders(comm, want.size());
    const int                 me      = comm->ThisRank();
    std::vector<Request>      mine;
    std::vector<unsigned int> k;
    std::vector<A2AMatrix<T>> got;

    for (unsigned int i = 0; i < want.size(); ++i)
    {
        if (fetcher[i] != me) continue;
        mine.push_back(want[i]);
        k.push_back(i);
    }
    fetch(got, mine);
    out.resize(want.size());
    for (unsigned int j = 0; j < k.size(); ++j)
    {
        out[k[j]] = std::move(got[j]);
    }
    for (unsigned int i = 0; i < want.size(); ++i)
    {
        if (fetcher[i] != me) out[i].resize(ni_, want[i].cols.size());
        comm->Broadcast(fetcher[i], out[i].data(), sizeof(T)*out[i].size());
    }
}

/******************************************************************************
 *               A2AMatrixBlockComputation template implementation            *
 ******************************************************************************/
// constructor /////////////////////////////////////////////////////////////////
template <typename T, typename Field, typename MetadataType, typename TIo>
A2AMatrixBlockComputation<T, Field, MetadataType, TIo>
::A2AMatrixBlockComputation(GridBase *grid,
                            const unsigned int orthogDim,
                            const unsigned int next, 
                            const unsigned int nstr,
                            const unsigned int blockSize, 
                            const unsigned int cacheBlockSize,
                            TimerArray *tArray)
: grid_(grid), nt_(grid->GlobalDimensions()[orthogDim]), orthogDim_(orthogDim)
, next_(next), nstr_(nstr), blockSize_(blockSize), cacheBlockSize_(cacheBlockSize)
, tArray_(tArray)
{
    mCache_.resize(nt_*next_*nstr_*cacheBlockSize_*cacheBlockSize_);
    mBuf_.resize(nt_*next_*nstr_*blockSize_*blockSize_);
}

#define START_TIMER(name) if (tArray_) tArray_->startTimer(name)
#define STOP_TIMER(name)  if (tArray_) tArray_->stopTimer(name)
#define GET_TIMER(name)   ((tArray_ != nullptr) ? tArray_->getDTimer(name) : 0.)

// execution ///////////////////////////////////////////////////////////////////
template <typename T, typename Field, typename MetadataType, typename TIo>
void A2AMatrixBlockComputation<T, Field, MetadataType, TIo>
::execute(const std::vector<Field> &left, const std::vector<Field> &right,
          A2AKernel<T, Field> &kernel, const FilenameFn &ionameFn,
          const FilenameFn &filenameFn, const MetadataFn &metadataFn)
{
    //////////////////////////////////////////////////////////////////////////
    // i,j   is first  loop over blockSize_ factors
    // ii,jj is second loop over cacheBlockSize_ factors for high perf contractions
    // iii,jjj are loops within cacheBlock
    // Total index is sum of these  i+ii+iii etc...
    //////////////////////////////////////////////////////////////////////////
    int    N_i = left.size();
    int    N_j = right.size();
    double flops, bytes, t_kernel;
    double nodes = grid_->NodeCount();
    
    int NBlock_i = N_i/blockSize_ + (((N_i % blockSize_) != 0) ? 1 : 0);
    int NBlock_j = N_j/blockSize_ + (((N_j % blockSize_) != 0) ? 1 : 0);

    for(int i=0;i<N_i;i+=blockSize_)
    for(int j=0;j<N_j;j+=blockSize_)
    {
        // Get the W and V vectors for this block^2 set of terms
        int N_ii = MIN(N_i-i,blockSize_);
        int N_jj = MIN(N_j-j,blockSize_);
        A2AMatrixSet<TIo> mBlock(mBuf_.data(), next_, nstr_, nt_, N_ii, N_jj);

        LOG(Message) << "All-to-all matrix block " 
                     << j/blockSize_ + NBlock_j*i/blockSize_ + 1 
                     << "/" << NBlock_i*NBlock_j << " [" << i <<" .. " 
                     << i+N_ii-1 << ", " << j <<" .. " << j+N_jj-1 << "]" 
                     << std::endl;
        // Series of cache blocked chunks of the contractions within this block
        flops    = 0.0;
        bytes    = 0.0;
        t_kernel = 0.0;
        for(int ii=0;ii<N_ii;ii+=cacheBlockSize_)
        for(int jj=0;jj<N_jj;jj+=cacheBlockSize_)
        {
            double t;
            int N_iii = MIN(N_ii-ii,cacheBlockSize_);
            int N_jjj = MIN(N_jj-jj,cacheBlockSize_);
            A2AMatrixSet<T> mCacheBlock(mCache_.data(), next_, nstr_, nt_, N_iii, N_jjj);

            START_TIMER("kernel");
            kernel(mCacheBlock, &left[i+ii], &right[j+jj], orthogDim_, t);
            STOP_TIMER("kernel");
            t_kernel += t;
            flops    += kernel.flops(N_iii, N_jjj);
            bytes    += kernel.bytes(N_iii, N_jjj);

            START_TIMER("cache copy");
            thread_for_collapse( 5,e,next_,{
              for(int s =0;s< nstr_;s++)
              for(int t =0;t< nt_;t++)
              for(int iii=0;iii< N_iii;iii++)
              for(int jjj=0;jjj< N_jjj;jjj++)
              {
                mBlock(e,s,t,ii+iii,jj+jjj) = mCacheBlock(e,s,t,iii,jjj);
              }
            });
            STOP_TIMER("cache copy");
        }

        // perf
        if (t_kernel > 0.)
        {
            LOG(Message) << "Kernel perf " << flops/t_kernel/1.0e3/nodes
                         << " Gflop/s/node " << std::endl;
            LOG(Message) << "Kernel perf " << bytes/t_kernel*1.0e6/1024/1024/1024/nodes
                         << " GB/s/node "  << std::endl;
        }

        // IO
        double       blockSize, ioTime;
        unsigned int myRank = grid_->ThisRank(), nRank  = grid_->RankCount();
    
        LOG(Message) << "Writing block to disk" << std::endl;
        ioTime = -GET_TIMER("IO: write block");
        START_TIMER("IO: total");
        makeFileDir(filenameFn(0, 0), grid_);
#ifdef HADRONS_A2AM_PARALLEL_IO
        grid_->Barrier();
        // make task list for current node
        nodeIo_.clear();
        for(int f = myRank; f < next_*nstr_; f += nRank)
        {
            IoHelper h;

            h.i  = i;
            h.j  = j;
            h.e  = f/nstr_;
            h.s  = f % nstr_;
            h.io = A2AMatrixIo<TIo>(filenameFn(h.e, h.s), 
                                    ionameFn(h.e, h.s), nt_, N_i, N_j);
            h.md = metadataFn(h.e, h.s);
            nodeIo_.push_back(h);
        }
        // parallel IO
        for (auto &h: nodeIo_)
        {
            saveBlock(mBlock, h);
        }
        grid_->Barrier();
#else
        // serial IO, for testing purposes only
        for(int e = 0; e < next_; e++)
        for(int s = 0; s < nstr_; s++)
        {
            IoHelper h;

            h.i  = i;
            h.j  = j;
            h.e  = e;
            h.s  = s;
            h.io = A2AMatrixIo<TIo>(filenameFn(h.e, h.s), 
                                    ionameFn(h.e, h.s), nt_, N_i, N_j);
            h.md = metadataFn(h.e, h.s);
            saveBlock(mfBlock, h);
        }
#endif
        STOP_TIMER("IO: total");
        blockSize  = static_cast<double>(next_*nstr_*nt_*N_ii*N_jj*sizeof(TIo));
        ioTime    += GET_TIMER("IO: write block");
        if (ioTime > 0.)
            LOG(Message) << "HDF5 IO done " << sizeString(blockSize) << " in "
                         << ioTime << " us ("
                         << blockSize/ioTime*1.0e6/1024/1024
                         << " MB/s)" << std::endl;
    }
}

// I/O handler /////////////////////////////////////////////////////////////////
template <typename T, typename Field, typename MetadataType, typename TIo>
void A2AMatrixBlockComputation<T, Field, MetadataType, TIo>
::saveBlock(const A2AMatrixSet<TIo> &m, IoHelper &h)
{
    if ((h.i == 0) and (h.j == 0))
    {
        START_TIMER("IO: file creation");
        h.io.initFile(h.md, blockSize_);
        STOP_TIMER("IO: file creation");
    }
    START_TIMER("IO: write block");
    h.io.saveBlock(m, h.e, h.s, h.i, h.j);
    STOP_TIMER("IO: write block");
}

#undef START_TIMER
#undef STOP_TIMER
#undef GET_TIMER

END_HADRONS_NAMESPACE

#endif // A2A_Matrix_hpp_
