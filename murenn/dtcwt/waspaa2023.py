import numpy as np
import dtcwt
import torch
import torch.nn.functional as F

from murenn.dtcwt.lowlevel import prep_filt


class DTCWTForward(torch.nn.Module):
    """The DTCWT used by Lostanlen et al., "Fitting Auditory Filterbanks with
    Multiresolution Neural Networks" (WASPAA 2023).

    Recreates the forward transform of murenn v0.1.dev0 (commit bc77e91), the
    version the paper's MuReNN student was written against. It differs from
    DTCWTDirect in its sampling: the first level is real-valued and not
    decimated, and at each further level the band-pass is taken on the
    low-passed signal before that signal is subsampled. Band-pass outputs
    therefore have lengths (T, T+2, T/2+3, ...) rather than (T/2, T/4, ...).
    Filters are zero-padded by half their length.

    Args:
        level1 (str): first-level biorthogonal wavelet filters.
        qshift (str): quarter-shift filters for levels 2 and coarser.
        J (int): number of levels (octaves) of decomposition. Default is 8.
        skip_hps (bool or list of bools): skip the band-pass at a given level.
        include_scale (bool or list of bools): also return the low-pass at
            each level.
        alternate_gh (bool): If True (default), use the dual filters
            (g0, g1) at odd levels j and conjugate the result, so that every
            band-pass is analytic.
    """

    def __init__(
        self,
        level1="near_sym_a",
        qshift="qshift_a",
        J=8,
        skip_hps=False,
        include_scale=False,
        alternate_gh=True,
    ):
        super().__init__()
        self.level1 = level1
        self.qshift = qshift
        self.J = J
        self.alternate_gh = alternate_gh

        h0o, _, h1o, _ = dtcwt.coeffs.biort(level1)
        self.register_buffer("h0o", prep_filt(h0o))
        self.register_buffer("h1o", prep_filt(h1o))

        h0a, h0b, g0a, g0b, h1a, h1b, g1a, g1b = dtcwt.coeffs.qshift(qshift)
        self.register_buffer("h0a", prep_filt(h0a))
        self.register_buffer("h0b", prep_filt(h0b))
        self.register_buffer("g0a", prep_filt(g0a))
        self.register_buffer("g0b", prep_filt(g0b))
        self.register_buffer("h1a", prep_filt(h1a))
        self.register_buffer("h1b", prep_filt(h1b))
        self.register_buffer("g1a", prep_filt(g1a))
        self.register_buffer("g1b", prep_filt(g1b))

        if isinstance(skip_hps, (list, tuple, np.ndarray)):
            self.skip_hps = skip_hps
        else:
            self.skip_hps = [skip_hps,] * self.J

        if isinstance(include_scale, (list, tuple, np.ndarray)):
            self.include_scale = include_scale
        else:
            self.include_scale = [include_scale,] * self.J

    @staticmethod
    def _filt(x, h):
        ch = x.shape[1]
        return F.conv1d(x, h.repeat(ch, 1, 1), padding=h.shape[-1] // 2, groups=ch)

    def forward(self, x):
        """
        Args:
            x (PyTorch tensor): shape (B, C, T), with T a multiple of 2**J.

        Returns:
            (yl, yh): yl is the coarsest low-pass (complex), or the list of
                low-passes if include_scale; yh is the list of J band-passes,
                real at level 1 and complex at levels 2 and coarser.
        """
        x_phis = [x.new_zeros([]),] * self.J
        x_psis = [x.new_zeros([]),] * self.J

        T = x.shape[-1]
        assert T % (2 ** self.J) == 0

        ## LEVEL 1 ##
        x_phi = self._filt(x, self.h0o)
        x_psis[0] = x.new_zeros([]) if self.skip_hps[0] else self._filt(x, self.h1o)
        if self.include_scale[0]:
            x_phis[0] = x_phi

        ## LEVEL 2 AND GREATER ##
        x_phia = x_phi
        x_phib = x_phi
        for j in range(1, self.J):
            if (j % 2 == 1) and self.alternate_gh:
                h0a, h1a, h0b, h1b = self.g0a, self.g1a, self.g0b, self.g1b
            else:
                h0a, h1a, h0b, h1b = self.h0a, self.h1a, self.h0b, self.h1b

            lo_a = self._filt(x_phia, h0a)
            lo_b = self._filt(x_phib, h0b)
            if self.skip_hps[j]:
                x_psi = x.new_zeros([])
            else:
                x_psi = np.sqrt(1 / 2) * (self._filt(lo_a, h1a) + 1j * self._filt(lo_b, h1b))
                if (j % 2 == 1) and self.alternate_gh:
                    x_psi = torch.conj(x_psi)
            x_phia = np.sqrt(1 / 2) * lo_a[:, :, ::2]
            x_phib = np.sqrt(1 / 2) * lo_b[:, :, ::2]

            x_psis[j] = x_psi
            if self.include_scale[j]:
                x_phis[j] = x_phia + 1j * x_phib

        if True in self.include_scale:
            return x_phis, x_psis
        return (x_phia + 1j * x_phib), x_psis
