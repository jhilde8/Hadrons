// Workaround for NVCC 11.5 + GCC 11 std::function incompatibility.
#ifdef __CUDACC__
#pragma nv_diag_suppress 20011
#endif

/*
 * Test_figure8_gpu.cpp
 *
 * Hadrons application: K->pipi type 1/2 (figure-8) correlators from our
 * pipeline only, MContraction::A2AFigureEight, on the same random A2A
 * vectors and meson fields as Test_figure8_compare. The two run as separate
 * jobs and their output files are compared with
 * PyXmlGen/tests/diff_figure8.py, so this one can run in layouts Masaaki's
 * modules cannot (MPI_t > 1, SIMD_t > 1) and the closer's ring reduce and
 * gather along t are exercised against his route B (fq_B).
 *
 * Same inputs: the RandomFermions modules are created in the same order
 * (V_l, W_l, V_s, W_s) from the same --seed, and Grid's parallel RNG is
 * independent of the decomposition, so both jobs hold identical vectors.
 * The meson fields come from A2AMesonField with the same parameters, but
 * written timeSliceIO, the layout A2AFigureEight reads.
 *
 * Loops as in fq_B: loop 1 = pion-like (mf_pi, W_l), loop 2 = kaon-like
 * ls_wv (mf_K, W_s), both at t_K = --th. tseps = --dmax, so tau = 0..dmax
 * covers Masaaki's window th + [dmin, dmax].
 *
 * This is also the executable for performance work on our path: it runs
 * none of Masaaki's modules.
 *
 * Output: fq_out/fig8_Gamma5_0_0_0_t<dmax>.0.h5. Compare against fq_B from
 * a Test_figure8_compare run with the same --grid, --seed, --nlow, --nlows,
 * --nhit, --th, --dmin, --dmax, --gammas:
 *   python3 PyXmlGen/tests/diff_figure8.py --ref-dir <masaaki>/fq_out \
 *       --dir fq_out --ref fq_B --fig8 fig8 --ioname Gamma5_0_0_0 \
 *       --tsep <dmax> --th <th> --dmin <dmin>
 *
 * Usage:
 *   mpirun -n 8 ./Test_figure8_gpu --grid 8.8.8.16 --mpi 1.1.2.4 --seed "1 2 3 4" \
 *          --nlow 4 --nlows 0 --nhit 2 --th 14 --dmax 3 \
 *          --maxRows 8 --maxBatches 2
 */

#define HADRONS_A2AM_IO_TYPE ComplexD
#include <Hadrons/Application.hpp>
#include <Hadrons/Modules.hpp>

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
    std::string v;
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
    globalPar.runId                = "figure8_gpu";
    globalPar.scheduler.schedulerType = "naive";
    globalPar.genetic.maxGen       = 1000;
    globalPar.genetic.maxCstGen    = 200;
    globalPar.genetic.popSize      = 20;
    globalPar.genetic.mutationRate = .1;
    application.setPar(globalPar);

    const int nt        = GridDefaultLatt()[Tp];
    const int nsc       = Ns*Nc;
    int nLow            = optInt(argv, argv + argc, "--nlow",       4);
    int nLowS           = optInt(argv, argv + argc, "--nlows",      0);
    int nHit            = optInt(argv, argv + argc, "--nhit",       2);
    int th              = optInt(argv, argv + argc, "--th",         nt - 2);
    int dmax            = optInt(argv, argv + argc, "--dmax",       3);
    int maxRows         = optInt(argv, argv + argc, "--maxRows",    8);
    int maxBatches      = optInt(argv, argv + argc, "--maxBatches", 2);
    int loopKernel      = optInt(argv, argv + argc, "--loopKernel", 0);
    std::string gammas  = optStr(argv, argv + argc, "--gammas",
                                 "GammaMU GammaMUGamma5 Identity Gamma5");
    std::string mfGamma = "Gamma5";
    std::string mfName  = mfGamma + "_0_0_0";
    const int   nI      = nLow + nHit*nsc;

    MUtilities::RandomVectorsPar rv;
    rv.Ls = 1; rv.output = ""; rv.multiFile = false;
    rv.size = nLow  + nHit*nt*nsc; application.createModule<MUtilities::RandomFermions>("V_l", rv);
    rv.size = nLow  + nHit*nsc;    application.createModule<MUtilities::RandomFermions>("W_l", rv);
    rv.size = nLowS + nHit*nt*nsc; application.createModule<MUtilities::RandomFermions>("V_s", rv);
    rv.size = nLowS + nHit*nsc;    application.createModule<MUtilities::RandomFermions>("W_s", rv);

    std::vector<LoopType> types = {{"pi", "V_l"}, {"K", "V_s"}};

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
        mfPar.timeSliceIO = true;
        application.createModule<MContraction::A2AMesonField>("mf_" + lt.name, mfPar);
    }

    MContraction::A2AFigureEightPar f8;
    f8.v            = "V_l";
    f8.w1           = "W_l";
    f8.w2           = "W_s";
    f8.mes1         = "mf_pi";
    f8.mes2         = "mf_K";
    f8.ionames1     = mfName;
    f8.ionames2     = mfName;
    f8.translations = std::to_string(th);
    f8.tseps        = std::to_string(dmax);
    f8.gammas1      = gammas;
    f8.gammas2      = gammas;
    f8.maxRows      = maxRows;
    f8.maxBatches   = maxBatches;
    f8.loopKernel   = (loopKernel != 0);
    f8.output       = "fq_out";
    application.createModule<MContraction::A2AFigureEight>("fig8", f8);

    application.run();

    Grid_finalize();
    return EXIT_SUCCESS;
}
