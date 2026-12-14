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
 *   fq_B   both loops from route B
 *   fq_A   both loops from route A                  (--all-routes)
 *   fq_AB  route A pion loop x route B kaon loop    (--all-routes)
 *
 * --nmom N gives the pion the first N of the 27 momenta with components in
 * {-1, 0, 1}, stably ordered by p^2 (the order of Test_figure8_gpu, so p = 0
 * first); each closer then runs once per pion momentum, named
 * <closer>_<ioname>. The kaon is always at zero momentum.
 *
 * Only route B runs by default: it is the reference for A2AFigureEight, and
 * route A (A2ANewPixW) costs ~10x the rest of the job. --all-routes adds
 * route A and the A/AB closers for checks of Masaaki's modules themselves.
 *
 * The meson fields are written by A2AMesonField from random vectors and
 * read back by LoadA2AMatrixDiskVector; the naive scheduler runs modules in
 * creation order, which the loader relies on. V_s exists only to make the
 * kaon field. A2AFigureEight joins this application once written.
 *
 * Output: fq_out/fq_B_<ioname>.0.h5 (+ fq_A_, fq_AB_ with --all-routes).
 * Compare with PyXmlGen/tests/diff_figure8.py, e.g. A vs B, or against
 * A2AFigureEight (Test_figure8_gpu with --broadcast, kaon at p = 0):
 *   diff_figure8.py fq_out/fq_B_Gamma5_0_0_0.0.h5 fq_out/fq_A_Gamma5_0_0_0.0.h5
 *   diff_figure8.py fq_out/fq_B_Gamma5_1_0_0.0.h5 \
 *       gpu/fq_out/fig8_Gamma5_1_0_0_t3.0.h5 --th 14 --dmin 0
 *
 * Usage:
 *   mpirun -n 1 ./Test_figure8_compare --grid 8.8.8.16 --mpi 1.1.1.1 --seed "1 2 3 4"
 *   mpirun -n 8 ./Test_figure8_compare --grid 8.8.8.16 --mpi 2.2.2.1 --seed "1 2 3 4" \
 *          --nlow 4 --nlows 2 --nhit 2 --th 14 --dmin 0 --dmax 3 --nmom 7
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
    std::vector<std::array<int, 3>> moms;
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
    const bool  allRoutes = GridCmdOptionExists(argv, argv + argc, "--all-routes");
    int nmom            = optInt(argv, argv + argc, "--nmom",      1);
    std::string mfGamma = "Gamma5";
    const int   nTime   = dmax - dmin + 1;
    const int   nI      = nLow + nHit*nsc;

    // The 27 momenta with components in {-1, 0, 1}, stably ordered by p^2,
    // as in Test_figure8_gpu.
    std::vector<std::array<int, 3>> moms;
    for (int x = -1; x <= 1; ++x)
    for (int y = -1; y <= 1; ++y)
    for (int z = -1; z <= 1; ++z)
    {
        moms.push_back({x, y, z});
    }
    std::stable_sort(moms.begin(), moms.end(), [](const std::array<int, 3> &a,
                                                  const std::array<int, 3> &b)
    {
        return a[0]*a[0] + a[1]*a[1] + a[2]*a[2] < b[0]*b[0] + b[1]*b[1] + b[2]*b[2];
    });
    assert(nmom >= 1 && nmom <= (int)moms.size());
    moms.resize(nmom);

    auto momPar = [](const std::array<int, 3> &p)
    {
        return std::to_string(p[0]) + " " + std::to_string(p[1]) + " " + std::to_string(p[2]);
    };
    auto ioname = [&mfGamma](const std::array<int, 3> &p)
    {
        return mfGamma + "_" + std::to_string(p[0]) + "_" + std::to_string(p[1])
               + "_" + std::to_string(p[2]);
    };

    MUtilities::RandomVectorsPar rv;
    rv.Ls = 1; rv.output = ""; rv.multiFile = false;
    rv.size = nLow  + nHit*nt*nsc; application.createModule<MUtilities::RandomFermions>("V_l", rv);
    rv.size = nLow  + nHit*nsc;    application.createModule<MUtilities::RandomFermions>("W_l", rv);
    rv.size = nLowS + nHit*nt*nsc; application.createModule<MUtilities::RandomFermions>("V_s", rv);
    rv.size = nLowS + nHit*nsc;    application.createModule<MUtilities::RandomFermions>("W_s", rv);

    std::vector<LoopType> types = {{"pi", "W_l", "V_l", nLow, moms},
                                   {"K", "W_s", "V_s", nLowS, {{0, 0, 0}}}};

    for (auto &lt: types)
    {
        MContraction::A2AMesonFieldPar mfPar;
        mfPar.leftBlock   = nI;
        mfPar.rightBlock  = 16;
        mfPar.left        = "W_l";
        mfPar.right       = lt.v;
        mfPar.output      = "mf_" + lt.name;
        mfPar.gammas      = mfGamma;
        mfPar.timeSliceIO = false;
        for (auto &p: lt.moms) mfPar.mom.push_back(momPar(p));
        application.createModule<MContraction::A2AMesonField>("mf_" + lt.name, mfPar);

        for (auto &p: lt.moms)
        {
            MIO::LoadA2AMatrixDiskVectorPar ldPar;
            ldPar.file          = "mf_" + lt.name + ".0/" + ioname(p) + ".h5";
            ldPar.dataset       = ioname(p);
            ldPar.diskVectorDir = ".";
            ldPar.cacheSize     = 4;
            application.createModule<MIO::LoadA2AMatrixDiskVector>(
                "mes_" + lt.name + "_" + ioname(p), ldPar);
        }
    }

    for (auto &lt: types)
    for (auto &p: lt.moms)
    {
        const int         cols = lt.nLowW + nHit*nt*nsc;
        const std::string tag  = lt.name + "_" + ioname(p);

        MContraction::A2ANewVxPiPar vxpi;
        vxpi.left         = "V_l";
        vxpi.mes          = "mes_" + tag;
        vxpi.tmes         = th;
        vxpi.delt_max     = dmax;
        vxpi.delt_min     = dmin;
        vxpi.ifDenseLeft  = false;
        vxpi.ifDenseMes   = true;
        vxpi.nLow         = nLow;
        vxpi.size         = cols;
        vxpi.siteBlock    = siteBlock;
        vxpi.modeBlock    = modeBlock;
        application.createModule<MContraction::A2ANewVxPi>("vxpi_" + tag, vxpi);

        MContraction::A2ANewVxWPar vxwB;
        vxwB.left         = "vxpi_" + tag;
        vxwB.right        = lt.w;
        vxwB.tref         = th;
        vxwB.delt_min     = dmin;
        vxwB.delt_max     = dmax;
        vxwB.ifDenseLeft  = false;
        vxwB.ifDenseRight = true;
        vxwB.nLow         = lt.nLowW;
        vxwB.tDense       = -1;
        application.createModule<MContraction::A2ANewVxW>("loopB_" + tag, vxwB);

        if (!allRoutes) continue;

        MContraction::A2ANewPixWPar pixw;
        pixw.right        = lt.w;
        pixw.mes          = "mes_" + tag;
        pixw.tmes         = th;
        pixw.delt_max     = dmax;
        pixw.delt_min     = dmin;
        pixw.ifDenseRight = true;
        pixw.ifDenseMes   = false;
        pixw.nLow         = lt.nLowW;
        pixw.size         = nI;
        pixw.siteBlock    = siteBlock;
        pixw.modeBlock    = modeBlock;
        application.createModule<MContraction::A2ANewPixW>("pixw_" + tag, pixw);

        MContraction::A2ANewVxWPar vxwA;
        vxwA.left         = "V_l";
        vxwA.right        = "pixw_" + tag;
        vxwA.tref         = th;
        vxwA.delt_min     = dmin;
        vxwA.delt_max     = dmax;
        vxwA.ifDenseLeft  = false;
        vxwA.ifDenseRight = true;
        vxwA.nLow         = nLow;
        vxwA.tDense       = th;
        application.createModule<MContraction::A2ANewVxW>("loopA_" + tag, vxwA);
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
    const std::string kaon = "K_" + ioname({0, 0, 0});
    for (auto &p: moms)
    {
        const std::string io = ioname(p), pion = "pi_" + io;

        closer("fq_B_" + io, "loopB_" + pion, "loopB_" + kaon);
        if (allRoutes)
        {
            closer("fq_A_" + io,  "loopA_" + pion, "loopA_" + kaon);
            closer("fq_AB_" + io, "loopA_" + pion, "loopB_" + kaon);
        }
    }

    if (Hadrons::mkdir("fq_out"))
    {
        HADRONS_ERROR(Io, "cannot create directory 'fq_out'");
    }

    application.run();

    Grid_finalize();
    return EXIT_SUCCESS;
}
