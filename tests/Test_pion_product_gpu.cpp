// Workaround for NVCC 11.5 + GCC 11 std::function incompatibility.
#ifdef __CUDACC__
#pragma nv_diag_suppress 20011
#endif

/*
 * Test_pion_product_gpu.cpp
 *
 * Hadrons application: two-pion products from MContraction::A2APixPi on
 * random A2A vectors, checked against A2AMesonFieldProductJH (CPU) run on
 * the same pion meson fields.
 *
 * The job: RandomFermions V_l, W_l -> A2AMesonField mf_pi (Gamma5 at --nmom
 * momenta, timeSliceIO) -> MIO::LoadDistributedA2AMesonField pi -> A2APixPi
 * pixpi, which writes dR and dL at every Delta of --deltas to
 * pixpi_out.0/<p>_d{R,L}<Delta>.tNNNN.h5.
 *
 * The reference: PyXmlGen/tests/gen_pixpi_compare.py reads mf_pi.0 and
 * writes a par file for A2AMesonFieldProductJH with the same products into
 * a directory of its own; PyXmlGen/diffs/diff_a2am.py then compares the two
 * trees file by file (same per-timeslice layout on both sides).
 *
 * Options:
 *   --nlow N      low modes (default 4)
 *   --nhit N      hits (default 2)
 *   --nmom N      pion momenta: the first N of the 27 with components in
 *                 {-1, 0, 1}, ordered by p^2 with (0,0,0) first. Must be
 *                 1, 7, 19 or 27 so every p has its -p (default 7)
 *   --deltas      Delta list (default "2 3")
 *   --rightBlock  A2AMesonField right block (default 16)
 *
 * Run with MPI_t > 1, so the products' owners and the left-cut fetches
 * cross t-groups.
 *
 * Usage:
 *   mpirun -n 8 ./Test_pion_product_gpu --grid 8.8.8.16 --mpi 1.1.2.4 \
 *          --nlow 4 --nhit 2 --nmom 7 --deltas "2 3"
 *   python3 PyXmlGen/tests/gen_pixpi_compare.py mf_pi --deltas 2 3 --out cpu
 *   ./A2AMesonFieldProductJH cpu/par.product.xml
 *   python3 PyXmlGen/diffs/diff_a2am.py cpu/pixpi_out.0 pixpi_out.0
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
    globalPar.runId                = "pion_product_regression";
    globalPar.scheduler.schedulerType = "naive";
    globalPar.genetic.maxGen       = 1000;
    globalPar.genetic.maxCstGen    = 200;
    globalPar.genetic.popSize      = 20;
    globalPar.genetic.mutationRate = .1;
    application.setPar(globalPar);

    const int nt          = GridDefaultLatt()[Tp];
    const int nsc         = Ns*Nc;
    int nLow              = optInt(argv, argv + argc, "--nlow",       4);
    int nHit              = optInt(argv, argv + argc, "--nhit",       2);
    int nmom              = optInt(argv, argv + argc, "--nmom",       7);
    int rightBlock        = optInt(argv, argv + argc, "--rightBlock", 16);
    std::string deltas    = optStr(argv, argv + argc, "--deltas",     "2 3");
    std::string mfGamma   = "Gamma5";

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

    std::vector<std::string> momPar;
    std::string              ionames;
    for (int m = 0; m < nmom; ++m)
    {
        momPar.push_back(std::to_string(moms[m][0]) + " " + std::to_string(moms[m][1])
                         + " " + std::to_string(moms[m][2]));
        ionames += (m ? " " : "") + mfGamma + "_" + std::to_string(moms[m][0]) + "_"
                   + std::to_string(moms[m][1]) + "_" + std::to_string(moms[m][2]);
    }

    MUtilities::RandomVectorsPar rv;
    rv.Ls = 1; rv.output = ""; rv.multiFile = false;
    rv.size = nLow + nHit*nt*nsc; application.createModule<MUtilities::RandomFermions>("V_l", rv);
    rv.size = nLow + nHit*nsc;    application.createModule<MUtilities::RandomFermions>("W_l", rv);

    MContraction::A2AMesonFieldPar mfPar;
    mfPar.leftBlock   = nLow + nHit*nsc;
    mfPar.rightBlock  = rightBlock;
    mfPar.left        = "W_l";
    mfPar.right       = "V_l";
    mfPar.output      = "mf_pi";
    mfPar.gammas      = mfGamma;
    mfPar.mom         = momPar;
    mfPar.timeSliceIO = true;
    application.createModule<MContraction::A2AMesonField>("mf_pi", mfPar);

    MIO::LoadDistributedA2AMesonFieldPar loadPar;
    loadPar.mes     = "mf_pi";
    loadPar.ionames = ionames;
    application.createModule<MIO::LoadDistributedA2AMesonField>("pi", loadPar);

    MContraction::A2APixPiPar pixpiPar;
    pixpiPar.mes    = "pi";
    pixpiPar.deltas = deltas;
    pixpiPar.output = "pixpi_out";
    application.createModule<MContraction::A2APixPi>("pixpi", pixpiPar);

    application.run();

    Grid_finalize();
    return EXIT_SUCCESS;
}
