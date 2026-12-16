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
 * Same inputs: each module's 4D RNG is seeded from the string
 * "<runId>-<module name>-<traj>" (ModuleBase::rng4d), not from --seed, so
 * runId and the RandomFermions names (V_l, W_l, V_s, W_s) must match
 * Test_figure8_compare. Grid's parallel RNG is independent of the
 * decomposition, so both jobs then hold identical vectors.
 * The meson fields come from A2AMesonField with the same parameters, but
 * written timeSliceIO and read back by MIO::LoadDistributedA2AMesonField
 * into the sets pi and K that A2AFigureEight fetches from.
 *
 * Loops as in fq_B: loop 1 = pion-like (mf_pi, W_l), loop 2 = kaon-like
 * ls_wv (mf_K, W_s), both at t_K = --th. tseps = --dmax, so tau = 0..dmax
 * covers Masaaki's window th + [dmin, dmax].
 *
 * This is also the executable for performance work on our path: it runs
 * none of Masaaki's modules. Scaling options, all defaulting to the
 * regression setup above:
 *   --translations  t_K list or ranges, e.g. "0..127" (default --th)
 *   --tseps         e.g. "16 24 32" (default --dmax)
 *   --nmom N        pion momenta: the first N of the 27 with components in
 *                   {-1, 0, 1}, ordered by p^2 with (0,0,0) first (default 1)
 *   --rightBlock N  A2AMesonField right block, which also sets the HDF5
 *                   chunk of the timeSliceIO files (default 16)
 * The kaon is always at (0,0,0), paired with every pion p. The t_K = --th,
 * tsep = --dmax slice of each pion p is unchanged by all of these, so a
 * scaled run still diffs against the small regression's fq_B_<ioname>.
 *
 * Output: fq_out/fig8_<ioname>_t<tsep>.0.h5 per pion momentum. Compare
 * against fq_B_<ioname> from a Test_figure8_compare run with the same
 * --grid, --nlow, --nlows, --nhit, --th, --dmax, --gammas, --nmom:
 *   python3 PyXmlGen/tests/diff_figure8.py <masaaki>/fq_out/fq_B_Gamma5_0_0_0.0.h5 \
 *       fq_out/fig8_Gamma5_0_0_0_t<dmax>.0.h5 --th <th> --dmin <dmin>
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
    int         nmom;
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
    int nLow            = optInt(argv, argv + argc, "--nlow",       4);
    int nLowS           = optInt(argv, argv + argc, "--nlows",      0);
    int nHit            = optInt(argv, argv + argc, "--nhit",       2);
    int th              = optInt(argv, argv + argc, "--th",         nt - 2);
    int dmax            = optInt(argv, argv + argc, "--dmax",       3);
    int maxRows         = optInt(argv, argv + argc, "--maxRows",    8);
    int maxBatches      = optInt(argv, argv + argc, "--maxBatches", 2);
    int loopKernel      = optInt(argv, argv + argc, "--loopKernel", 0);
    int nmom            = optInt(argv, argv + argc, "--nmom",       1);
    int rightBlock      = optInt(argv, argv + argc, "--rightBlock", 16);
    std::string gammas  = optStr(argv, argv + argc, "--gammas",
                                 "GammaMU GammaMUGamma5 Identity Gamma5");
    std::string trans   = optStr(argv, argv + argc, "--translations", std::to_string(th));
    std::string tseps   = optStr(argv, argv + argc, "--tseps",        std::to_string(dmax));
    std::string mfGamma = "Gamma5";
    const int   nI      = nLow + nHit*nsc;

    // The 27 momenta with components in {-1, 0, 1}, stably ordered by p^2.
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

    // A2AMesonField's par strings and ionames for the first n momenta.
    auto momPar = [&moms](const int n)
    {
        std::vector<std::string> v;
        for (int m = 0; m < n; ++m)
        {
            v.push_back(std::to_string(moms[m][0]) + " " + std::to_string(moms[m][1])
                        + " " + std::to_string(moms[m][2]));
        }
        return v;
    };
    auto ionames = [&moms, &mfGamma](const int n)
    {
        std::string s;
        for (int m = 0; m < n; ++m)
        {
            s += (m ? " " : "") + mfGamma + "_" + std::to_string(moms[m][0]) + "_"
                 + std::to_string(moms[m][1]) + "_" + std::to_string(moms[m][2]);
        }
        return s;
    };
    MUtilities::RandomVectorsPar rv;
    rv.Ls = 1; rv.output = ""; rv.multiFile = false;
    rv.size = nLow  + nHit*nt*nsc; application.createModule<MUtilities::RandomFermions>("V_l", rv);
    rv.size = nLow  + nHit*nsc;    application.createModule<MUtilities::RandomFermions>("W_l", rv);
    rv.size = nLowS + nHit*nt*nsc; application.createModule<MUtilities::RandomFermions>("V_s", rv);
    rv.size = nLowS + nHit*nsc;    application.createModule<MUtilities::RandomFermions>("W_s", rv);

    // The kaon takes the first momentum only, (0,0,0).
    std::vector<LoopType> types = {{"pi", "V_l", nmom}, {"K", "V_s", 1}};

    for (auto &lt: types)
    {
        MContraction::A2AMesonFieldPar mfPar;
        mfPar.leftBlock   = nI;
        mfPar.rightBlock  = rightBlock;
        mfPar.left        = "W_l";
        mfPar.right       = lt.v;
        mfPar.output      = "mf_" + lt.name;
        mfPar.gammas      = mfGamma;
        mfPar.mom         = momPar(lt.nmom);
        mfPar.timeSliceIO = true;
        application.createModule<MContraction::A2AMesonField>("mf_" + lt.name, mfPar);

        MIO::LoadDistributedA2AMesonFieldPar loadPar;
        loadPar.mes     = "mf_" + lt.name;
        loadPar.ionames = ionames(lt.nmom);
        application.createModule<MIO::LoadDistributedA2AMesonField>(lt.name, loadPar);
    }

    MContraction::A2AFigureEightPar f8;
    f8.type         = 0;
    f8.v            = "V_l";
    f8.w1           = "W_l";
    f8.w2           = "W_s";
    f8.mes1         = "pi";
    f8.mes2         = "K";
    f8.ionames1     = ionames(nmom);
    f8.ionames2     = ionames(1);
    f8.translations = trans;
    f8.tseps        = tseps;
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
