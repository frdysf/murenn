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


class MuReNN(torch.nn.Module):
    """The MuReNN student of Lostanlen et al. (WASPAA 2023): one learnable Conv1d per DTCWT octave,
    applied to the real and imaginary parts, then the squared modulus.

    Port of lostanlen2023waspaa/student.py:151-201 without its Lightning training wrapper. Parameter
    names match the paper's (`psis.<j>.weight`), so its checkpoints load directly.

    Args:
        Q (list of int): number of filters per octave j = 0..J-1, finest octave first. The paper
            derives it from a teacher's octave tags: Q[j] = count of channels tagged j.
        stride (int): hop between output frames, in input samples.
        Q_multiplier (int): kernel size of octave j is Q_multiplier * Q[j]. Default 16, as in the
            paper.

    Input (B, T) or (B, 1, T), with T a multiple of 2**len(Q). Output (B, sum(Q), T_out), channels
    ordered from low to high frequency (the paper flips the finest-first octave order).
    """

    def __init__(self, Q, stride, Q_multiplier=16):
        super().__init__()
        self.Q = list(Q)
        self.J_psi = len(self.Q) - 1
        self.stride = stride
        self.tfm = DTCWTForward(J=1 + self.J_psi, alternate_gh=True, include_scale=False)

        psis = []
        for j in range(1 + self.J_psi):
            kernel_size = Q_multiplier * self.Q[j]
            # The first two levels share a sampling rate; each further level halves it.
            stride_j = stride if j == 0 else stride // (2 ** (j - 1))
            psis.append(torch.nn.Conv1d(
                in_channels=1,
                out_channels=self.Q[j],
                kernel_size=kernel_size,
                stride=stride_j,
                bias=False,
                padding=kernel_size // 2,
            ))
        self.psis = torch.nn.ModuleList(psis)

    def forward(self, x):
        x = x.reshape(x.shape[0], 1, x.shape[-1])
        _, x_levels = self.tfm(x)
        Ux = []
        for j_psi in range(1 + self.J_psi):
            x_level = x_levels[j_psi].type(torch.complex64) / (2 ** j_psi)
            Wx_real = self.psis[j_psi](x_level.real)
            Wx_imag = self.psis[j_psi](x_level.imag)
            Ux_j = Wx_real * Wx_real + Wx_imag * Wx_imag
            if j_psi == 0:
                N_j = Ux_j.shape[-1]
            else:
                Ux_j = Ux_j[:, :, :N_j]
            Ux.append(Ux_j)
        Ux = torch.cat(Ux, dim=1)
        # Flip the channel axis so that frequencies range from low to high.
        return torch.flip(Ux, dims=(-2,))
