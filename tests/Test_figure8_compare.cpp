// Workaround for NVCC 11.5 + GCC 11 std::function incompatibility.
#ifdef __CUDACC__
#pragma nv_diag_suppress 20011
#endif

/*
 * Test_figure8_compare.cpp
 *
 * Hadrons application: K->pipi type 1/2 (figure-8) loops built by Masaaki's
 * two module routes from the same random A2A vectors and meson fields, each
 * closed by his A2AFourQuarkContractionMT, in one run:
 *
 *   route A  A2ANewPixW -> A2ANewVxW (tDense = th)
 *   route B  A2ANewVxPi -> A2ANewVxW (tDense = -1)
 *
 * Two loop types share the hadron time th: a pion-like loop (light W) and a
 * kaon-like ls_wv loop (strange W). The closer pairs them as mat1 = pion,
 * mat2 = kaon over the operator window th + [dmin, dmax]:
 *
 *   fq_A   both loops from route A
 *   fq_B   both loops from route B
 *   fq_AB  route A pion loop x route B kaon loop
 *
 * The meson fields are written by A2AMesonField from random vectors and
 * read back by LoadA2AMatrixDiskVector; the naive scheduler runs modules in
 * creation order, which the loader relies on. V_s exists only to make the
 * kaon field. A2AFigureEight joins this application once written.
 *
 * Output: fq_out/fq_{A,B,AB}.0.h5. Compare, e.g. A vs B:
 *   for d in $(h5ls fq_out/fq_A.0.h5 | awk '{print $1}'); do \
 *     h5diff fq_out/fq_A.0.h5 fq_out/fq_B.0.h5 /$d /${d/fq_A/fq_B} \
 *       || echo "MISMATCH $d"; done
 *
 * Usage:
 *   mpirun -n 1 ./Test_figure8_compare --grid 8.8.8.16 --mpi 1.1.1.1 --seed "1 2 3 4"
 *   mpirun -n 8 ./Test_figure8_compare --grid 8.8.8.16 --mpi 2.2.2.1 --seed "1 2 3 4" \
 *          --nlow 4 --nlows 2 --nhit 2 --th 14 --dmin 0 --dmax 3
 *
 * Masaaki's modules require MPI_t = SIMD_t = 1, and Hadrons puts SIMD lanes
 * in t first by default, so run with
 *   export HADRONS_SIMD_MASK="1 1 1 0"
 * On a GPU build (4 vComplexD lanes) that gives the layout [1 2 2 1]. Hadrons'
 * red-black grids then need local x even and local y, z multiples of 4: on
 * 8.8.8.16 at most --mpi 4.2.2.1; for more ranks enlarge the spatial volume,
 * e.g. --grid 8.16.16.16 --mpi 4.4.2.1.
 */

#define HADRONS_A2AM_IO_TYPE ComplexD
#include <Hadrons/Application.hpp>
#include <Hadrons/Modules.hpp>
#include <Hadrons/Modules/MIO/LoadA2AMatrixDiskVector.hpp>
#include <Hadrons/Modules/MContraction/A2ANewPixW.hpp>
#include <Hadrons/Modules/MContraction/A2ANewVxPi.hpp>
#include <Hadrons/Modules/MContraction/A2ANewVxW.hpp>
#include <Hadrons/Modules/MContraction/A2AFourQuarkContractionMT.hpp>

using namespace Grid;
using namespace Hadrons;

static int optInt(char **begin, char **end, const std::string &opt, int fallback)
{
    if (GridCmdOptionExists(begin, end, opt))
        return std::stoi(GridCmdOptionPayload(begin, end, opt));
    return fallback;
}

static std::string optStr(char **begin, char **end, const std::string &opt,
                          const std::string &fallback)
{
    if (GridCmdOptionExists(begin, end, opt))
        return GridCmdOptionPayload(begin, end, opt);
    return fallback;
}

struct LoopType
{
    std::string name;
    std::string w;
    std::string v;
    int         nLowW;
};

int main(int argc, char *argv[])
{
    Grid_init(&argc, &argv);
    HadronsLogError.Active(GridLogError.isActive());
    HadronsLogWarning.Active(GridLogWarning.isActive());
    HadronsLogMessage.Active(GridLogMessage.isActive());
    HadronsLogIterative.Active(GridLogIterative.isActive());
    HadronsLogDebug.Active(GridLogDebug.isActive());

    Application application;

    Application::GlobalPar globalPar;
    globalPar.trajCounter.start    = 0;
    globalPar.trajCounter.end      = 1;
    globalPar.trajCounter.step     = 1;
    globalPar.runId                = "figure8_regression";
    globalPar.scheduler.schedulerType = "naive";
    globalPar.genetic.maxGen       = 1000;
    globalPar.genetic.maxCstGen    = 200;
    globalPar.genetic.popSize      = 20;
    globalPar.genetic.mutationRate = .1;
    application.setPar(globalPar);

    const int nt        = GridDefaultLatt()[Tp];
    const int nsc       = Ns*Nc;
    int nLow            = optInt(argv, argv + argc, "--nlow",      4);
    int nLowS           = optInt(argv, argv + argc, "--nlows",     0);
    int nHit            = optInt(argv, argv + argc, "--nhit",      2);
    int th              = optInt(argv, argv + argc, "--th",        nt - 2);
    int dmin            = optInt(argv, argv + argc, "--dmin",      0);
    int dmax            = optInt(argv, argv + argc, "--dmax",      3);
    int siteBlock       = optInt(argv, argv + argc, "--siteBlock", 4);
    int modeBlock       = optInt(argv, argv + argc, "--modeBlock", 8);
    std::string gammas  = optStr(argv, argv + argc, "--gammas",
                                 "GammaMU GammaMUGamma5 Identity Gamma5");
    std::string sctypes = optStr(argv, argv + argc, "--sctypes", "0 1 2 3");
    std::string mfGamma = "Gamma5";
    std::string mfName  = mfGamma + "_0_0_0";
    const int   nTime   = dmax - dmin + 1;
    const int   nI      = nLow + nHit*nsc;

    MUtilities::RandomVectorsPar rv;
    rv.Ls = 1; rv.output = ""; rv.multiFile = false;
    rv.size = nLow  + nHit*nt*nsc; application.createModule<MUtilities::RandomFermions>("V_l", rv);
    rv.size = nLow  + nHit*nsc;    application.createModule<MUtilities::RandomFermions>("W_l", rv);
    rv.size = nLowS + nHit*nt*nsc; application.createModule<MUtilities::RandomFermions>("V_s", rv);
    rv.size = nLowS + nHit*nsc;    application.createModule<MUtilities::RandomFermions>("W_s", rv);

    std::vector<LoopType> types = {{"pi", "W_l", "V_l", nLow}, {"K", "W_s", "V_s", nLowS}};

    for (auto &lt: types)
    {
        MContraction::A2AMesonFieldPar mfPar;
        mfPar.leftBlock   = nI;
        mfPar.rightBlock  = 16;
        mfPar.left        = "W_l";
        mfPar.right       = lt.v;
        mfPar.output      = "mf_" + lt.name;
        mfPar.gammas      = mfGamma;
        mfPar.mom         = {"0 0 0"};
        mfPar.timeSliceIO = false;
        application.createModule<MContraction::A2AMesonField>("mf_" + lt.name, mfPar);

        MIO::LoadA2AMatrixDiskVectorPar ldPar;
        ldPar.file          = "mf_" + lt.name + ".0/" + mfName + ".h5";
        ldPar.dataset       = mfName;
        ldPar.diskVectorDir = ".";
        ldPar.cacheSize     = 4;
        application.createModule<MIO::LoadA2AMatrixDiskVector>("mes_" + lt.name, ldPar);
    }

    for (auto &lt: types)
    {
        const int cols = lt.nLowW + nHit*nt*nsc;

        MContraction::A2ANewPixWPar pixw;
        pixw.right        = lt.w;
        pixw.mes          = "mes_" + lt.name;
        pixw.tmes         = th;
        pixw.delt_max     = dmax;
        pixw.delt_min     = dmin;
        pixw.ifDenseRight = true;
        pixw.ifDenseMes   = false;
        pixw.nLow         = lt.nLowW;
        pixw.size         = nI;
        pixw.siteBlock    = siteBlock;
        pixw.modeBlock    = modeBlock;
        application.createModule<MContraction::A2ANewPixW>("pixw_" + lt.name, pixw);

        MContraction::A2ANewVxWPar vxwA;
        vxwA.left         = "V_l";
        vxwA.right        = "pixw_" + lt.name;
        vxwA.tref         = th;
        vxwA.delt_min     = dmin;
        vxwA.delt_max     = dmax;
        vxwA.ifDenseLeft  = false;
        vxwA.ifDenseRight = true;
        vxwA.nLow         = nLow;
        vxwA.tDense       = th;
        application.createModule<MContraction::A2ANewVxW>("loopA_" + lt.name, vxwA);

        MContraction::A2ANewVxPiPar vxpi;
        vxpi.left         = "V_l";
        vxpi.mes          = "mes_" + lt.name;
        vxpi.tmes         = th;
        vxpi.delt_max     = dmax;
        vxpi.delt_min     = dmin;
        vxpi.ifDenseLeft  = false;
        vxpi.ifDenseMes   = true;
        vxpi.nLow         = nLow;
        vxpi.size         = cols;
        vxpi.siteBlock    = siteBlock;
        vxpi.modeBlock    = modeBlock;
        application.createModule<MContraction::A2ANewVxPi>("vxpi_" + lt.name, vxpi);

        MContraction::A2ANewVxWPar vxwB;
        vxwB.left         = "vxpi_" + lt.name;
        vxwB.right        = lt.w;
        vxwB.tref         = th;
        vxwB.delt_min     = dmin;
        vxwB.delt_max     = dmax;
        vxwB.ifDenseLeft  = false;
        vxwB.ifDenseRight = true;
        vxwB.nLow         = lt.nLowW;
        vxwB.tDense       = -1;
        application.createModule<MContraction::A2ANewVxW>("loopB_" + lt.name, vxwB);
    }

    auto closer = [&](const std::string &name, const std::string &mat1, const std::string &mat2)
    {
        MContraction::A2AFourQuarkContractionMTPar fq;
        fq.ntmat1  = nTime;
        fq.ntmat2  = nTime;
        fq.indent1 = 0;
        fq.indent2 = 0;
        fq.field   = "V_l";
        fq.sctypes = sctypes;
        fq.output  = "fq_out";
        fq.mat1    = mat1;
        fq.mat2    = mat2;
        fq.gammas1 = gammas;
        fq.gammas2 = gammas;
        application.createModule<MContraction::A2AFourQuarkContractionMT>(name, fq);
    };
    closer("fq_A",  "loopA_pi", "loopA_K");
    closer("fq_B",  "loopB_pi", "loopB_K");
    closer("fq_AB", "loopA_pi", "loopB_K");

    if (Hadrons::mkdir("fq_out"))
    {
        HADRONS_ERROR(Io, "cannot create directory 'fq_out'");
    }

    application.run();

    Grid_finalize();
    return EXIT_SUCCESS;
}
