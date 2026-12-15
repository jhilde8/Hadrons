/*
 * LoadDistributedA2AMesonField.hpp, part of Hadrons (https://github.com/aportelli/Hadrons)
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
#ifndef Hadrons_MIO_LoadDistributedA2AMesonField_hpp_
#define Hadrons_MIO_LoadDistributedA2AMesonField_hpp_

#include <Hadrons/Global.hpp>
#include <Hadrons/Module.hpp>
#include <Hadrons/ModuleFactory.hpp>
#include <Hadrons/A2AMatrix.hpp>

BEGIN_HADRONS_NAMESPACE

/******************************************************************************
 *                      LoadDistributedA2AMesonField                          *
 ******************************************************************************
 *  Loads the meson fields written by A2AMesonField with timeSliceIO,
 *
 *      <mes>.<traj>/<ioname>.tNNNN.h5
 *
 *  for every ioname of the space-separated list ionames and every global
 *  time, into one A2ADistributedMatrix<ComplexD>: each slice is read only
 *  by the rank that owns it and kept there (cast to ComplexD on read), so
 *  the job holds a single copy of the fields, named by their ionames.
 */
BEGIN_MODULE_NAMESPACE(MIO)

class LoadDistributedA2AMesonFieldPar: Serializable
{
public:
    GRID_SERIALIZABLE_CLASS_MEMBERS(LoadDistributedA2AMesonFieldPar,
                                    std::string, mes,
                                    std::string, ionames);
};

template <typename FImpl>
class TLoadDistributedA2AMesonField: public Module<LoadDistributedA2AMesonFieldPar>
{
public:
    FERM_TYPE_ALIASES(FImpl, );
public:
    // constructor
    TLoadDistributedA2AMesonField(const std::string name);
    // destructor
    virtual ~TLoadDistributedA2AMesonField(void) {};
    // dependency relation
    virtual std::vector<std::string> getInput(void);
    virtual std::vector<std::string> getOutput(void);
    // setup
    virtual void setup(void);
    // execution
    virtual void execute(void);
private:
    std::vector<std::string> ionames_;
};

MODULE_REGISTER_TMP(LoadDistributedA2AMesonField, TLoadDistributedA2AMesonField<FIMPL>, MIO);

/******************************************************************************
 *               TLoadDistributedA2AMesonField implementation                 *
 ******************************************************************************/
// constructor /////////////////////////////////////////////////////////////////
template <typename FImpl>
TLoadDistributedA2AMesonField<FImpl>::TLoadDistributedA2AMesonField(const std::string name)
: Module<LoadDistributedA2AMesonFieldPar>(name)
{}

// dependencies/products ///////////////////////////////////////////////////////
template <typename FImpl>
std::vector<std::string> TLoadDistributedA2AMesonField<FImpl>::getInput(void)
{
    std::vector<std::string> in;

    return in;
}

template <typename FImpl>
std::vector<std::string> TLoadDistributedA2AMesonField<FImpl>::getOutput(void)
{
    std::vector<std::string> out = {getName()};

    return out;
}

// setup ///////////////////////////////////////////////////////////////////////
template <typename FImpl>
void TLoadDistributedA2AMesonField<FImpl>::setup(void)
{
    ionames_ = strToVec<std::string>(par().ionames);
    if (ionames_.empty())
    {
        HADRONS_ERROR(Size, "ionames is empty");
    }
    envCreate(A2ADistributedMatrix<ComplexD>, getName(), 1,
              envGetGrid(FermionField), ionames_);
}

// execution ///////////////////////////////////////////////////////////////////
template <typename FImpl>
void TLoadDistributedA2AMesonField<FImpl>::execute(void)
{
    auto                                           &mes = envGet(A2ADistributedMatrix<ComplexD>, getName());
    GridBase                                       *grid = envGetGrid(FermionField);
    const unsigned int                             nt = mes.getNt();
    std::vector<A2AMatrixIo<HADRONS_A2AM_IO_TYPE>> io;
    A2AMatrixLoadTimings                           timings;

    LOG(Message) << "Loading " << ionames_.size() << " meson field(s) '" << par().mes
                 << "' (" << nt << " timeslices each)" << std::endl;
    for (auto &ioname: ionames_)
    for (unsigned int t = 0; t < nt; ++t)
    {
        std::stringstream ss;

        ss << par().mes << "." << vm().getTrajectory() << "/" << ioname
           << ".t" << std::setfill('0') << std::setw(4) << t << ".h5";
        io.emplace_back(ss.str(), ioname, 1);
    }
    mes.load(io, &timings);

    // read: max is what the job waits on, sum the total work
    double   readMax = timings.read, readSum = timings.read;
    uint64_t bytes   = timings.bytes, fileBytes = timings.fileBytes;

    grid->GlobalMax(readMax);
    grid->GlobalSum(readSum);
    grid->GlobalSum(bytes);
    grid->GlobalSum(fileBytes);
    LOG(Message) << "Loaded " << io.size() << " slices of " << mes.getNi() << "x"
                 << mes.getNj() << ", " << sizeString(fileBytes) << " on disk, "
                 << sizeString(bytes) << " in memory; read max " << readMax
                 << " us, sum " << readSum << " us; boss: " << timings.files
                 << " files, read " << timings.read << " us, cast " << timings.cast
                 << " us, total " << timings.total << " us" << std::endl;
}

END_MODULE_NAMESPACE

END_HADRONS_NAMESPACE

#endif // Hadrons_MIO_LoadDistributedA2AMesonField_hpp_
