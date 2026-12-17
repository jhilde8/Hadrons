// Workaround for NVCC 11.5 + GCC 11 std::function incompatibility.
#ifdef __CUDACC__
#pragma nv_diag_suppress 20011
#endif

/*
 * Test_k2pipi_type12_gpu.cpp
 *
 * Hadrons application: K->pipi type 1/2 (figure-8) correlators on random
 * A2A vectors, through the GPU job's schedule:
 *
 *   RandomFermions V_l, W_l, V_s, W_s
 *   -> A2AMesonField mf_pi (pion momenta), mf_K (kaon at rest), timeSliceIO
 *   -> MIO::LoadDistributedA2AMesonField pi, K
 *   -> A2AFigureEight fig8_t0, type 0 (with --type0 1)
 *   -> A2AFigureEight fig8_t1, type 1, the pi K products formed inside
 *   -> A2APixPi pixpi, the pi_p pi_-p products at each Delta
 *   -> A2AFigureEight fig8_t2, type 2 on every product of pixpi
 *
 * The naive scheduler runs the modules in this order, so the type 1 and
 * type 2 instances run on either side of the products, as in production.
 *
 * Reference jobs, compared with separate runs and a python diff of the
 * output files:
 *   fig8_t0  Test_figure8_gpu with the same options (bitwise):
 *              python3 PyXmlGen/tests/diff_figure8.py \
 *                  <figure8>/fq_out/fig8_Gamma5_0_0_0_t7.0.h5 \
 *                  fq_out/fig8_t0_Gamma5_0_0_0_t7.0.h5
 *   fig8_t1, fig8_t2  the MT job on the same vectors (to come).
 * Both share this job's vectors only if runId and the RandomFermions names
 * match: each module's 4D RNG is seeded from "<runId>-<module name>-<traj>"
 * (ModuleBase::rng4d), and Grid's parallel RNG does not depend on the
 * decomposition.
 *
 * Options (defaults in brackets):
 *   --nlow, --nlows, --nhit  low modes of V_l/W_l and V_s/W_s, hits [4 0 2]
 *   --nmom N        pion momenta: the first N of the 27 with components in
 *                   {-1, 0, 1}, ordered by p^2 with (0,0,0) first; N is 1,
 *                   7, 19 or 27, the sets closed under p -> -p [7]
 *   --deltas        pipi separations, e.g. "6 8" [6]
 *   --tseps         e.g. "7 9" [7]
 *   --translations  t_K list or ranges [0..nt-1]
 *   --gammas        [GammaMU GammaMUGamma5 Identity Gamma5]
 *   --maxRows, --maxBatches, --loopKernel   fig8 blocking [8 2 0]
 *   --rightBlock N  A2AMesonField right block [16]
 *   --type0 1       also run fig8_t0
 *   --pixpiOut      also write the products to pixpi_out.0/
 *
 * Output: fq_out/fig8_t0_<pion ioname>_t<tsep>.0.h5 (--type0 1) and
 * fq_out/fig8_t1_<pair>_t<tsep>.0.h5, fq_out/fig8_t2_<pair>_t<tsep>.0.h5,
 * <pair> the two-pion state's name (pionPairName, e.g. p001_dR6); for
 * type 1 its momentum is the loop-1 pion's.
 *
 * Usage:
 *   mpirun -n 8 ./Test_k2pipi_type12_gpu --grid 8.8.8.16 --mpi 1.1.2.4 \
 *          --seed "1 2 3 4"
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

    // runId as Test_figure8_gpu and Test_figure8_compare, so all three hold
    // the same vectors.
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
    int maxRows         = optInt(argv, argv + argc, "--maxRows",    8);
    int maxBatches      = optInt(argv, argv + argc, "--maxBatches", 2);
    int loopKernel      = optInt(argv, argv + argc, "--loopKernel", 0);
    int nmom            = optInt(argv, argv + argc, "--nmom",       7);
    int rightBlock      = optInt(argv, argv + argc, "--rightBlock", 16);
    int type0           = optInt(argv, argv + argc, "--type0",      0);
    bool pixpiOut       = GridCmdOptionExists(argv, argv + argc, "--pixpiOut");
    std::string gammas  = optStr(argv, argv + argc, "--gammas",
                                 "GammaMU GammaMUGamma5 Identity Gamma5");
    std::string deltas  = optStr(argv, argv + argc, "--deltas", "6");
    std::string tseps   = optStr(argv, argv + argc, "--tseps",  "7");
    std::string trans   = optStr(argv, argv + argc, "--translations",
                                 "0.." + std::to_string(nt - 1));
    std::string mfGamma = "Gamma5";
    const int   nI      = nLow + nHit*nsc;

    if (nmom != 1 && nmom != 7 && nmom != 19 && nmom != 27)
    {
        std::cerr << "--nmom must be 1, 7, 19 or 27 (sets closed under p -> -p)"
                  << std::endl;
        Grid_finalize();
        return EXIT_FAILURE;
    }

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
    f8.v            = "V_l";
    f8.w1           = "W_l";
    f8.w2           = "W_s";
    f8.mes2         = "K";
    f8.ionames2     = ionames(1);
    f8.translations = trans;
    f8.tseps        = tseps;
    f8.gammas1      = gammas;
    f8.gammas2      = gammas;
    f8.maxRows      = maxRows;
    f8.maxBatches   = maxBatches;
    f8.loopKernel   = (loopKernel != 0);
    f8.output       = "fq_out";

    f8.mes1     = "pi";
    f8.ionames1 = ionames(nmom);
    if (type0)
    {
        f8.type   = 0;
        f8.deltas = "";
        application.createModule<MContraction::A2AFigureEight>("fig8_t0", f8);
    }

    f8.type   = 1;
    f8.deltas = deltas;
    application.createModule<MContraction::A2AFigureEight>("fig8_t1", f8);

    MContraction::A2APixPiPar pixpiPar;
    pixpiPar.mes    = "pi";
    pixpiPar.deltas = deltas;
    pixpiPar.output = pixpiOut ? "pixpi_out" : "";
    application.createModule<MContraction::A2APixPi>("pixpi", pixpiPar);

    // every product of pixpi
    f8.type     = 2;
    f8.deltas   = "";
    f8.mes1     = "pixpi";
    f8.ionames1 = "";
    application.createModule<MContraction::A2AFigureEight>("fig8_t2", f8);

    application.run();

    Grid_finalize();
    return EXIT_SUCCESS;
}
