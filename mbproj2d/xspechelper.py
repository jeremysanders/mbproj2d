# Copyright (C) 2016 Jeremy Sanders <jeremy@jeremysanders.net>
#
# This program is free software; you can redistribute it and/or
# modify it under the terms of the GNU Lesser General Public
# License as published by the Free Software Foundation; either
# version 3 of the License, or (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
# Lesser General Public License for more details.
#
# You should have received a copy of the GNU Lesser General Public License
# along with this program; if not, write to the Free Software Foundation,
# Inc., 51 Franklin Street, Fifth Floor, Boston, MA  02110-1301, USA.

"""Module to interrogate xspec to get count rates and luminosities
given model parameters.

"""

import subprocess
import os
import select
import atexit
import re
import sys
import signal

from astropy.io import fits
import numpy as N

def deleteFile(filename):
    """Delete file, ignoring errors."""
    try:
        os.unlink(filename)
    except OSError:
        pass

def channelFractions(rmf, emin_keV, emax_keV, pi_min=None, pi_max=None):
    """Get fraction of each response channel which is inside range.

    Returns an array with a value for each channel in the response, from 0
    (outside) to 1 (completely inside). If a PI range is given it is used
    instead of the energies, which selects whole channels.

    :param rmf: response filename
    :param emin_keV: minimum energy (keV)
    :param emax_keV: maximum energy (keV)
    :param pi_min: first PI channel (inclusive, as numbered in response)
    :param pi_max: last PI channel (inclusive, as numbered in response)
    """

    if (pi_min is None) != (pi_max is None):
        raise RuntimeError('Both pi_min and pi_max must be given')

    with fits.open(rmf) as rmff:
        ebounds = rmff['EBOUNDS'].data
        chan = ebounds['CHANNEL'].astype(N.int64)
        chanmin = ebounds['E_MIN'].astype(N.float64)
        chanmax = ebounds['E_MAX'].astype(N.float64)

    if pi_min is not None:
        if pi_min > pi_max or pi_min < chan.min() or pi_max > chan.max():
            raise RuntimeError(
                'PI range %g to %g is invalid for response with channels %i to %i' %
                (pi_min, pi_max, chan.min(), chan.max()))
        return N.where((chan >= pi_min) & (chan <= pi_max), 1., 0.)

    overlap = N.minimum(chanmax, emax_keV) - N.maximum(chanmin, emin_keV)
    return N.clip(overlap / (chanmax-chanmin), 0, 1)

# keep track of xspec invocations which need finishing
_finishatexit = []

# tcl code to do an infinite evaluation of commands until end
# includes commands by default
#   - set trace elements to Fe abundance (1.0 by default)
tclloop = '''
autosave off
xset APEC_TRACE_ABUND Fe
while { 1 } {
 set s [gets stdin]
 if { [eof stdin] } {
   tclexit
 }
 eval $s
}
'''

class XSpecHelper:
    """A helper to get count rates for temperature and densities."""

    specialcode = '@S@T@V'
    specialre = re.compile('%s (.*) %s' % (specialcode, specialcode))
    xspeccmd = 'xspec'

    def __init__(self):
        try:
            self.xspecsub = subprocess.Popen(
                [self.xspeccmd],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                bufsize=1,
                universal_newlines=True
            )
        except OSError:
            raise RuntimeError('Failed to start xspec')

        self.throwAwayOutput()
        self.tempoutput = None
        self.chanfracs = None
        _finishatexit.append(self)

        self.write('set SCODE %s\n' % self.specialcode)

        # debugging
        logfile = os.path.join(os.environ['HOME'], 'xspec.log.%i' % id(self))
        deleteFile(logfile)
        #self.xspecsub.stdin.write('log %s\n' % logfile)

        # form of xspec loop where it doesn't blow up if this program
        # closes its stdin
        self.write(tclloop)

    def write(self, text):
        self.xspecsub.stdin.write(text)#.encode('utf-8'))

    def loadXCM(self, xcmfile):
        """Load an xcm file into xspec."""
        assert os.path.exists(xcmfile)
        self.write('@%s\n' % xcmfile)
        self.throwAwayOutput()

    def throwAwayOutput(self):
        """Ignore output from program until no more data available."""
        while True:
            i, o, e = select.select([self.xspecsub.stdout.fileno()], [], [], 0)
            if i:
                t = os.read(i[0], 1024)
                if not t:  # file was closed
                    break
            else:
                break

    def readResult(self):
        """Return result from xspec."""
        search = None
        while not search:
            line = self.xspecsub.stdout.readline()
            #line = line.decode('utf-8')
            search = XSpecHelper.specialre.search(line)
        return search.group(1)

    def setAbund(self, abund):
        """Set model abundance."""
        self.write('abund %s\n' % abund)
        self.throwAwayOutput()

    def getRate(self):
        """Get rate from current model in current range."""
        self.write('puts "$SCODE [tcloutr plot data model] $SCODE"\n')
        chanrates = N.array(self.readResult().split(), dtype=N.float64)
        return float( N.sum(chanrates*self.chanfracs) )

    def getFlux(self, emin_keV, emax_keV):
        """Get flux from current model in energy range given."""
        self.write('flux %e %e\n' % (emin_keV, emax_keV))
        self.write('puts "$SCODE [tcloutr flux] $SCODE"\n')
        flux = float( self.readResult().split()[0] )
        return flux

    def changeResponse(self, rmf, arf, minenergy_keV, maxenergy_keV,
                       pi_min=None, pi_max=None):
        """Create a fake spectrum using the response and use range given.

        If pi_min and pi_max (inclusive) are given, use these channels instead
        of energies.
        """

        self.setPlaw(0.1, 1.7, 1)
        self.tempoutput = '/tmp/mbproj2d_temp_%i.fak' % os.getpid()
        deleteFile(self.tempoutput)
        self.write('data none\n')

        if arf is None:
            arf = 'none'
        elif not os.path.isfile(arf):
            raise RuntimeError('ARF does not exist')
        if not os.path.isfile(rmf):
            raise RuntimeError('RMF does not exist')

        # This is the range we are interested in getting rates for.
        # Xspec can only ignore whole channels, which loses the channels at
        # the edges of the range. Instead, we include them here and scale
        # their rates by the fraction of the channel inside the range.
        fracs = channelFractions(
            rmf, minenergy_keV, maxenergy_keV, pi_min=pi_min, pi_max=pi_max)
        chans = N.nonzero(fracs)[0]
        if len(chans) == 0:
            raise RuntimeError('No response channels in range')
        self.chanfracs = fracs[chans[0]:chans[-1]+1]

        self.write('fakeit none & %s & %s & y & foo & %s & 1.0\n' %
            (rmf, arf, self.tempoutput))

        # only include these channels (xspec always numbers them from 1)
        self.write('ignore **:**-**\n')
        self.write('notice **:%i-%i\n' % (chans[0]+1, chans[-1]+1))

        # for getting the rates in each channel
        self.write('cpd /null\n')
        self.write('setplot channel\n')
        self.throwAwayOutput()

    def dummyResponse(self):
        """Make a wide-energy band dummy response."""
        self.write('data none\n')
        self.write('dummyrsp 0.01 100. 10000\n')
        self.throwAwayOutput()

    def setPlaw(self, NH_1022pcm2, gamma, norm):
        """Set an absorbed powerlaw model."""
        self.write(
            'model TBabs(powerlaw) & %g & %g & %g\n' %
            (NH_1022pcm2, gamma, norm)
        )
        self.throwAwayOutput()

    def setApec(self, NH_1022pcm2, T_keV, Z_solar, redshift, norm):
        """Set an absorbed apec model."""
        self.write(
            'model TBabs(apec) & %g & %g & %g & %g & %g\n' %
            (NH_1022pcm2, T_keV, Z_solar, redshift, norm)
        )
        self.throwAwayOutput()

    def finish(self):
        self.write('tclexit\n')
        #self.xspecsub.stdin.flush()
        self.throwAwayOutput()
        self.xspecsub.stdout.close()
        self.xspecsub.wait()
        if self.tempoutput:
            deleteFile(self.tempoutput)
        del _finishatexit[ _finishatexit.index(self) ]

class XSpecContext:
    """Manager to handle creating xspec instance and cleaning up."""

    def __enter__(self):
        self.xspec = XSpecHelper()
        return self.xspec

    def __exit__(self, ttype, value, tb):
        self.xspec.finish()

def _finishXSpecs():
    """Finish any remaining xspecs if finish() does not get called above."""
    while _finishatexit:
        _finishatexit[0].finish()

atexit.register(_finishXSpecs)

# multiprocessing doesn't call atexit unless we do this
def sigterm(num, frame):
    _finishXSpecs()
    sys.exit()
signal.signal(signal.SIGTERM, sigterm)
