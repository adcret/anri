.. _theory_refiner:

A refiner that needs no spot shape
==================================

The refiner's task is each population's orientation and strain, from the recorded cells (:doc:`recording`), with
no model of any spot's shape. This chapter derives one. Its observables are exactly linear in each voxel's
distribution of deformation, and linear in a few shape-free moments of that distribution where a population's omega
extent is small against the time its voxel spends in the beam (:eq:`rf-beam-taylor`). Where it is not, no finite set
of moments describes a row's light (:eq:`rf-beam-closure`), and the chapter says how far its estimates then stray. What
noise, the cut, the group rule, the pixels and the instrument do to it is proved, term by term, as an identity
or a bound computed from the geometry and the data. Where no bound can exist, the chapter proves that too.

*Cell* means, as in :doc:`recording`, one pixel in one frame of one dty row.

It builds on :doc:`robustness`, whose lemmas it uses: a fixed weight leaves the linear fit unbiased at an exact mean (:eq:`ref-bias`, :eq:`rf-weight-score`), symmetry
protects a separated location (:eq:`ref-symmetric`), a spread moves a mean at second order (:eq:`ref-spread-mean`),
light beyond a region is bounded by its variance (:eq:`ref-tail`), and splitting merged light by shape is
bias-dominated (:eq:`ref-split`), which is why this refiner never does it.

Assumptions
-----------

Nothing is assumed about the shape of any spot, about a population's orientation or strain distribution, or about
the shape of the detector's point spread beyond (A5). The assumptions are:

- **(A1) Counting.** Counts are Poisson and independent over cells given the light (:eq:`rec-poisson`); they are
  recorded by the cut and the group rule (:eq:`rec-recorded`).
- **(A2) Kinematic scattering.** Every photon of a sub-volume in reflection :math:`h` has the scattering vector
  :math:`\vec{g} = \matr{F}\vec{g}_0` of that sub-volume. Here :math:`\vec{g}_0 = \matr{U}_k\matr{B}\vec{h}` is
  fixed per population :math:`k` (the indexer's orientation), and :math:`\matr{F}` is the sub-volume's
  reciprocal-lattice deformation: any 3 × 3 matrix, its rotation and its strain together. For a real-space
  distortion :math:`\matr{\beta}`, :math:`\matr{F} = (\matr{I} + \matr{\beta})^{-T} \approx \matr{I} - \matr{\beta}^T`
  (:eq:`lim-reciprocal`): statements about dislocations or compatibility are about :math:`\matr{\beta}`, not
  :math:`\matr{F}`.
- **(A3) Integrated intensity.** Over a complete rotation through the reflection, a sub-volume of volume
  :math:`dV` gives :math:`|F_h|^2 A_{kh}\, L(\vec{g}) P(\vec{g})\, dV` photons, each weighted by
  :math:`w_{bk}(\omega)`: the beam's weight of the population's voxel in dty row :math:`b` at the omega :math:`\omega`
  at which that photon diffracts, along the scan's path (:eq:`int-beam-weight`, :eq:`int-dty-motion`). :math:`|F_h|^2`
  is the structure factor and :math:`A_{kh}` the transmission (:doc:`intensity`). :math:`L` and :math:`P` are the
  Lorentz and polarisation factors at the sub-volume's own diffraction (:eq:`int-lorentz`, :eq:`int-pol`). The weight
  at the population's mean omega in the reflection, :math:`\bar\omega_{kh}`, is :math:`a_{bk} =
  w_{bk}(\bar\omega_{kh})`. A voxel off the axis crosses the beam as omega turns, so the photons' weights differ from
  :math:`a_{bk}`, by :eq:`rf-beam-taylor`.
- **(A4) The instrument.** The incoming wavevector's direction and the wavelength vary from photon to photon,
  independently of the sample. The detector moves each photon by a displacement independent of the sample (the
  point spread; the sensor's depth, up to its mean, which the geometry holds).
- **(A5) The point spread is a factor.** Every spot is the point spread convolved with something non-negative and
  otherwise arbitrary: the sample, the beam and the sensor add spread, never remove it. Only its characteristic
  function at :math:`2\pi k` per pixel is used (:eq:`rf-alias-bound`). In words: no spot is ever sharper than the
  detector's own blur, so a spot's centre is pinned well within a pixel.
- **(A6) The instrument's omega kernel is a factor.** Every peak's omega profile is the instrument's omega kernel
  convolved with something non-negative and otherwise arbitrary. The floor used is a Gaussian whose variance is
  :eq:`rf-omega-kernel` with three widths (horizontal and vertical convergence, bandwidth), measured on a single
  rotation of an undeformed Si crystal, by a fit that includes the peaks' tails (:eq:`rf-si-tails`), and taken at the
  low end of their uncertainty. It must be a factor of the kernel, so its variance is that of the kernel's Gaussian
  parts only (:eq:`rf-omega-factor`). It is an operating condition of
  the refinement: such a Si scan, with reflections on at least two rings, is measured with every experiment
  (:eq:`rf-omega-identify`). The kernel is never fitted to the sample.

- **(A7) A focused beam is Gaussian across dty.** Its profile is :eq:`int-profile` with no flat top, of sd
  :math:`\sigma_b` measured per experiment, so its weight and every derivative of it are known in closed form.

The geometry (detector, beam profile across dty, wavelength) is known from calibration (:doc:`calibration`).

The method
----------

In the order it runs. The rest of the chapter derives each step and what it costs.

1. Each population gets, in each reflection, one soft box: a Gaussian weight centred on its predicted spot, which
   fades to zero before every unmeasured cell (:eq:`rf-fade`). Soft boxes overlap freely. Nothing is merged, and no
   spot is dropped for touching a gap.
2. A soft box's width is computed, not chosen: the narrowest that keeps the error of every photon's weight below the
   counting noise of every population whose light reaches it (:eq:`rf-window-width`), from the indexer's error,
   spread and photon count.
3. Each soft box gives, per dty row, the counts, first moments and :math:`|\vec{g}|^2` of its cells, each cell divided
   by its Lorentz and polarisation factors and its frame's monitor (:eq:`rf-statistic`).
4. Their expectation is linear in every population's volume, first moment and metric, with coefficients from the
   geometry and the beam, to first order in each population's extent about its prediction (:eq:`rf-window`). One
   linear least-squares solve gives them all (:eq:`rf-linear`). Error bars come from the residuals, in blocks of one
   row and frame (:eq:`rf-harris`).
5. The beam's weights are moved to each population's own mean omega, from its fitted first moment, and the solve is
   repeated until the means stop moving (:eq:`rf-mean-omega`): the indexer's error then leaves the model.
6. The solve is repeated with every width doubled. Where the two disagree beyond their noise, the expansion has
   failed, and the population is reported as not determined (:eq:`rf-width-check`). Its beam parameter
   :math:`\kappa_w`, which doubling cannot test, is reported with it (:eq:`rf-window-norms`).

The estimand
------------

A population :math:`k` is a distribution :math:`\mu_k` of volume over :math:`\matr{F}` (total :math:`V_k`). Its
**deformation moments** are

.. math::
    :label: rf-moments

    Y_k^{(0)} = V_k, \qquad
    \matr{Y}_k^{(1)} = \int \matr{F}\, d\mu_k, \qquad
    \matr{Y}_k^{C} = \int \matr{F}^T\matr{F}\, d\mu_k, \qquad
    \matr{Y}_k^{(2)} = \int \matr{F} \otimes \matr{F}\, d\mu_k,

**Definition:** the deformation moments.

By (A2), for every reflection and whatever :math:`\mu_k`,

.. math::

    \int \vec{g}\, d\mu_k = \matr{Y}_k^{(1)}\vec{g}_0, \qquad
    \int |\vec{g}|^2\, d\mu_k = \vec{g}_0^T\matr{Y}_k^{C}\vec{g}_0, \qquad
    \int \vec{g}\vec{g}^T d\mu_k = \matr{Y}_k^{(2)}[\vec{g}_0, \vec{g}_0].

**Proof:** ``tests/theory/test_refiner.py::test_photon_moments_linear`` (linearity of the integral; any number of
sub-volumes, symbolic).

The count, first moment and metric give :math:`1+9+6=16` unknowns per population. Including
all observable second moments instead gives at most :math:`1+9+36=46`. Their definition needs
only the sample. The mean deformation is :math:`\matr{Y}^{(1)}/V`. The mean of
:math:`\matr{F}^T\matr{F}`, :math:`\matr{Y}^C/V`, is the population's mean metric: its strain, exactly, whatever its
rotations (:eq:`rf-invariant`). The spread is :math:`\matr{Y}^{(2)}/V - (\matr{Y}^{(1)}/V)^{\otimes 2}`. Turning
these into a mean rotation and a mean strain is a separate, exact step with its own second-order terms
(:eq:`ref-spread-mean`); it is not part of the fit.

**The rank of the second moments.** Write :math:`T_{ap,bq}=\int F_{ap}F_{bq}\,d\mu`,
a symmetric matrix on the nine entries of :math:`\matr F`, with 45 independent entries.
Each photon gives the same reflection on both sides of the outer product. For an ideal
isolated population, let :math:`\mathcal P` take these moments to the six components of
:math:`\int(\matr F\vec g_0)(\matr F\vec g_0)^T d\mu` for each available reflection.
With :math:`r=\dim\operatorname{span}\{\vec g_0\vec g_0^T\}`,

.. math::
    :label: rf-second-rank

    (\mathcal P T)_{ab}(\vec g_0)=\sum_{pq} S_{ab,pq}\,g_{0p}g_{0q},\qquad
    S_{ab,pq}=\tfrac12(T_{ap,bq}+T_{aq,bp}),\qquad
    \operatorname{rank}\mathcal P=6r,\quad Y^C_{pq}=\sum_a S_{aa,pq}.

The product :math:`g_{0p}g_{0q}` is symmetric. Interchanging the two pairs in :math:`T`
shows that :math:`S` is symmetric also in :math:`a,b`. Every such array occurs in the
linear span by setting :math:`T_{ap,bq}=S_{ab,pq}`. Each of the six output components
thus has a separate rank-:math:`r` design. For :math:`r=6`, the kernel consists exactly
of arrays antisymmetric in both :math:`a,b` and :math:`p,q`. There are nine, one for
each pair of unequal output axes and unequal input axes, independently exchanging the two
products in a two-by-two minor. Even a positive definite covariance permits small
perturbations in these directions. The trace recovers the six metric components, leaving
only 30 further components. Replacing raw with central moments subtracts a known product
at fixed count and mean. Beam overlap, the instrument and missing directions can reduce
the rank further. This count gives no guarantee of resolution on a scan.

**Proof:** ``tests/theory/test_refine_iteration.py::test_second_rank`` (expand the measured
products before integrating, exhibit the kernel and check the joint ranks over the rationals).

The statistics
--------------

For a region :math:`R` of cells (below) and a feature :math:`f`, the statistic is the recorded values summed with each
cell's own Lorentz and polarisation factor divided out, and each frame's monitor ratio :math:`M_j / M_{\text{ref}}`
(after the recording, which acts on raw counts; :eq:`rec-monitor`):

.. math::
    :label: rf-statistic

    T_R[f] = \sum_{p \in R} \frac{M_{\text{ref}}}{M_j}\, \frac{r_p\, f(\hat{\vec{g}}_p)}{L(\hat{\vec{g}}_p)\, P(\hat{\vec{g}}_p)},
    \qquad f \in \{1,\ \vec{g},\ |\vec{g}|^2,\ \vec{g}\vec{g}^T\}.

Here :math:`\hat{\vec{g}}_p` is the scattering vector, in the sample frame, of the cell's centre at its frame's
centre :math:`\omega_j`, computed from the lab origin with the nominal wavelength and beam.

**Definition:** the refiner's statistics.

Why the factors are divided out per cell. A population's photons in a reflection are weighted by the Lorentz factor
of each sub-volume (A3). That factor varies across the population with the sub-volume's rotation :math:`\vec{d}`,
:math:`L \propto 1 + \vec{l}^T\vec{d}`, so the light's mean is not the volume's:

.. math::
    :label: rf-weight

    \operatorname{E}\left[(1 + \vec{l}^T\vec{d})\exp([\vec{d}]_\times)\right]
    = \matr{I} + \tfrac{1}{2}(\matr{S} - \operatorname{tr}\matr{S}\,\matr{I}) + [\matr{S}\vec{l}]_\times + O(d^3),
    \qquad \matr{S} = \operatorname{Cov}(\vec{d}),

the unweighted mean (:eq:`ref-spread-mean`) plus a turn, with :math:`|\vec{l}| \approx |\cot\eta|`. That is a turn of :math:`|\matr{S}\vec{l}| \sim \sigma^2|\cot\eta|`:
:math:`1.49 \times 10^{-3}` rad for a 1° spread at :math:`|\sin\eta| = 0.2`, against orientation contrasts
of :math:`10^{-4}` rad. Each photon's factor depends only on where it diffracts, so dividing every cell by its own
:math:`L P` makes every reflection weight a population's sub-volumes by their volume alone. The cell's position
stands in for the photon's. Where the instrument displaces the photon (the point spread, the pixels, the convergence),
the factor divided out is the read place's, not the photon's own: :eq:`rf-kernel-lp` gives the terms that leaves.

**Proof:** ``tests/theory/test_refiner.py::test_weighted_mean``

A weight that depends on the sub-volume but cannot be divided out per cell (the transmission's variation with the
diffracted direction, which depends on the voxel) enters the same way: as a known coefficient times
:math:`\matr{Y}^{(2)}`. So the model stays linear.

Rotation invariance
-------------------

For every rotation :math:`\matr{R}` and every :math:`\matr{F} = \matr{R}\matr{U}`,

.. math::
    :label: rf-invariant

    |\matr{R}\matr{U}\vec{g}_0|^2 = \vec{g}_0^T\matr{U}^T\matr{U}\vec{g}_0, \qquad
    \hat{\vec{g}}_p = \matr{R}_z(\omega_j - \omega)\,\vec{g}\ \Rightarrow\ |\hat{\vec{g}}_p| = |\vec{g}|.

Each photon's :math:`|\vec{g}|^2` therefore sees its sub-volume's strain and nothing of its orientation. The frames'
binning in omega changes only a rotation about the axis, so it changes :math:`|\vec{g}|` not at all: per photon, the
strain observable is exact through any orientation spread and any frame width. A row's sum is not: its photons are
weighted by the beam at the omega where each diffracts, and that omega depends on the sub-volume's orientation and
strain together (:eq:`rf-beam-taylor`).

**Proof:** ``tests/theory/test_refiner.py::test_rotation_invariant``

The beam's weight within a peak
-------------------------------

The renderer folds the beam's weight into every peak (:eq:`int-fold`); a moment refiner cannot, since it has no shape
to fold it into. This section derives what that costs. Take a voxel at radius :math:`r` from the axis, with lab
coordinates :math:`(\zeta, \upsilon)` along and across the beam at omega :math:`\bar\omega`. Over a further turn
:math:`\delta` its dty (:eq:`dif-dty`, beam along :math:`x`) moves by

.. math::
    :label: rf-beam-motion

    \text{dty}_v(\bar\omega + \delta) - \text{dty}_v(\bar\omega) = -\zeta\sin\delta - \upsilon(\cos\delta - 1),
    \qquad |\cdot| \le 2r\,|\sin(\delta/2)| \le r|\delta|,
    \qquad \frac{d\,\text{dty}_v}{d\omega} = -\zeta,\quad \frac{d^2\text{dty}_v}{d\omega^2} = \upsilon .

The move is one component of the voxel's chord. Its rate is the voxel's position along the ray: exactly the
coordinate a single projection does not see.

**Proof:** ``tests/theory/test_refiner.py::test_beam_motion``

A photon of population :math:`k` in reflection :math:`h` diffracts at :math:`\bar\omega_{kh} + \delta`. Its offset
:math:`\delta` is its sub-volume's (a function of :math:`\matr{F}\vec{g}_0`) plus the instrument's (:eq:`rf-omega-kernel`,
independent by (A4)). Write :math:`s_{kh}` for the offset's standard deviation over the population's photons. In row
:math:`b` the photon's weight is :math:`w(\delta) = P(u(\delta))`, with :math:`P` the beam's profile as the voxel sees
it (:eq:`int-beam-weight`) and :math:`u = \text{dty}_b - \text{dty}_v` the voxel's offset from the row along the
scan's path. Its rate :math:`u'` is :math:`\zeta` plus the rate :math:`r_f` of dty with omega in a fly scan
(:eq:`int-dty-motion`). Taylor's theorem with the chain rule gives

.. math::
    :label: rf-beam-taylor

    \big|w(\delta) - a_{bk} - w'(0)\,\delta\big| \le \tfrac{1}{2}\big(\|P''\|\,(r + |r_f|)^2 + \|P'\|\,r\big)\,\delta^2,
    \qquad w'(0) = P'(u)\,(\zeta + r_f),
    \qquad \|P'\| = \frac{e^{-1/2}}{\sigma_b},\quad \|P''\| = \frac{1}{\sigma_b^2}

for a Gaussian profile of sd :math:`\sigma_b` and peak 1. A voxel's own extent convolves the profile with a probability
density, which raises neither norm, so these hold for voxels of any shape. The parameter is
:math:`\kappa_{kh} = (r + |r_f|)\,s_{kh}/\sigma_b`: how many beam widths the voxel crosses while the population
diffracts.

**Proof:** ``tests/theory/test_refiner.py::test_beam_taylor`` (the second derivative by the chain rule; the Gaussian's
critical points and values).

For a Gaussian beam, a Gaussian offset and linear motion, the weight is exactly :eq:`int-fold` with :math:`\beta =
-u_0 c/\sigma_b^2` and :math:`\gamma = -c^2/\sigma_b^2` (:math:`c = \zeta + r_f`, :math:`u_0` the row's offset at
:math:`\bar\omega`). In row :math:`b` the population then keeps, and is centred at,

.. math::
    :label: rf-beam-gauss

    \frac{\sigma_b}{\sqrt{\sigma_b^2 + c^2 s^2}}\exp\!\left(-\frac{u_0^2}{2(\sigma_b^2 + c^2 s^2)}\right),
    \qquad
    \operatorname{E}_b[\delta] = -\frac{u_0\, c\, s^2}{\sigma_b^2 + c^2 s^2}:

the beam it sees is widened to :math:`\sigma_b\sqrt{1 + \kappa^2}`, by its own spread, and each row sees a different
part of its omega profile. At FWHM 1 µm, :math:`c = 200` µm and :math:`s = 0.1°`, :math:`\kappa = 0.82`, and a row one
:math:`\sigma_b` off the voxel sees the omega offset's mean moved by :math:`8.6 \times 10^{-4}` rad, against
orientation contrasts of :math:`10^{-4}`.

**Proof:** ``tests/theory/test_refiner.py::test_beam_gauss``

No finite set of moments fixes a row's light. Two omega distributions with the same mass, mean and variance, A
(:math:`\pm s`, half each) and B (0 with :math:`1 - q`, :math:`\pm s/\sqrt{q}` with :math:`q/2` each), lit by a Gaussian
beam centred on the voxel, keep

.. math::
    :label: rf-beam-closure

    e^{-\kappa^2/2}
    \quad\text{and}\quad
    1 - q + q\,e^{-\kappa^2/2q},
    \qquad \text{B} - \text{A} = \frac{(1/q - 1)\,\kappa^4}{8} + O(\kappa^6):

0.607 against 0.784 at :math:`q = 1/4`, :math:`\kappa = 1`. In general the row's light is the series
:math:`\sum_m P^{(m)}(u_0)\,c^m \operatorname{E}[\delta^m]/m!`, so moments up to order :math:`n` fix it only to order
:math:`\kappa^n` (here :math:`n = 2`; the third moments, zero for both, leave the fourth order). A moment model is
therefore an expansion in :math:`\kappa`, not an identity.

**Proof:** ``tests/theory/test_refiner.py::test_beam_closure``

What this does to the statistics. For a centred feature :math:`\tilde f` (:eq:`rf-centre`), the misfit of
:math:`a_{bk}\int\tilde f\,d\mu_k` against the true :math:`\int w(\delta)\tilde f\,d\mu_k` has a first-order part
:math:`w'(0)\int\delta\tilde f\,d\mu_k`. With :math:`\delta` measured from the population's mean, the counts
(:math:`\tilde f = 1`) have none, and every other feature's is a covariance. To first order
:math:`\delta = \vec{c}_h\cdot(\matr{F} - \matr{I})\vec{g}_0`, with :math:`\vec{c}_h` the gradient of the diffraction
omega with :math:`\vec{g}` (its rotation part is :eq:`dif-rotation-motion`), so for a first-moment feature

.. math::
    :label: rf-beam-first

    w'(0)\int\delta\,(\matr{F}\vec{g}_0 - \vec{g}_R)\,d\mu_k
    \ \text{is linear in}\ Y^{(0)}_k, \matr{Y}^{(1)}_k, \matr{Y}^{(2)}_k,
    \qquad
    \Big|w'(0)\int\delta\tilde f\,d\mu_k\Big| \le e^{-1/2}\,\kappa_{kh}\,V_k\,\operatorname{sd}_k(\tilde f).

**Proof:** ``tests/theory/test_refiner.py::test_beam_first_order_linear`` (three sub-volumes, symbolic; the covariance
bound by Cauchy-Schwarz).

So the first-order term could enter :math:`\matr{G}` through the second moments, with coefficients of the geometry
alone. :doc:`limits` does not use second moments for the means (a free spread absorbs them), and modelling this term
would tie every mean to its spread by :math:`\kappa`. So it is bounded, not modelled: both terms of
:eq:`rf-beam-taylor` and :eq:`rf-beam-first` go into :math:`\bar\Delta`. For the rotation about the axis
(:math:`\operatorname{sd}(\tilde f) = s`), at FWHM 1 µm and :math:`r = 200` µm, the first-order bound
:math:`e^{-1/2}\kappa s` is :math:`8.7 \times 10^{-6}`, :math:`7.8 \times 10^{-5}` and :math:`8.7 \times 10^{-4}`
rad at :math:`s = 0.01°`, :math:`0.03°` and :math:`0.1°` (:math:`\kappa` = 0.082, 0.25, 0.82). It stays below
:math:`10^{-4}` rad for :math:`s` up to 0.068°, 0.034° and 0.021° at :math:`r` = 50, 200 and 500 µm. Near
:math:`\eta = 0` and 180° a rotation's omega offset is magnified by :math:`|\cot\eta|` (:eq:`dif-rotation-motion`), so
:math:`s` is larger there than the population's spread.

**Proof:** ``tests/theory/test_refiner.py::test_beam_numbers``

The moment refiner is therefore sound where every population's omega extent, times its voxel's distance from the axis,
is well below the beam: undeformed and annealed grains (instrument-limited, :math:`s \lesssim 0.01°`), or small
samples. For maps wanted accurate to a voxel, the condition is weaker (:eq:`rf-beam-voxel`). Where it is not, the rows do not see one common unknown per population: they see different parts of its omega
profile, and the bound grows as :math:`\kappa s`. The light is still exactly linear in each population's
distribution (A3), and the expectation of any region's sum is

.. math::
    :label: rf-beam-exact

    \operatorname{E}\big[T_{R,b}[f]\big] = \sum_k |F_h|^2 A_{kh}\int w_{bk}\big(\bar\omega_{kh} + \delta(\matr{F})\big)
    f(\matr{F}\vec{g}_0)\, K_R(\matr{F})\, d\mu_k(\matr{F}) - (\text{the cut and the group rule}),

with :math:`K_R` the probability that a photon of :math:`\matr{F}` lands in :math:`R`. Where the instrument's own
omega offset matters, the weight is averaged with :math:`K_R` over it. This is the indexer's model (:eq:`idx-linear`), whose
unknowns are occupancies of orientations, each with its own projection angle.

**Definition:** the expectation of a region's sum, by (A1)-(A4); :eq:`rf-hist` is its special case.

**What** :math:`\kappa` **is not.** It is not a window around a starting point. The solve is linear in the moments
wherever it starts, and the indexer's orientation only places the boxes, whose margins hold for rotations of any size
(:eq:`rf-box-margin-exact`): a start further off needs a larger box, not a smaller :math:`\kappa`. :math:`\kappa`
measures what is treated as one unknown: the omega extent of one population's own light. Two populations of one
voxel each have their own mean omega and weight, and orientation changing from voxel to voxel, boundaries included,
enters :math:`\matr{G}` through each population's mean omega. Only the spread within a population enters
:math:`\kappa`. That mean omega is the indexer's, known only within :math:`e/|\sin\eta|`. Taken as exact, its error
moves the population across the ray by :math:`(r + |r_f|)\,e/|\sin\eta|`: 0.71 :math:`\sigma_b` for :math:`e =
10^{-4}` rad at 1.5 mm from the axis, :math:`|\sin\eta| = 0.5` and a 1 µm FWHM. That changes the weight of the rows a
beam width away by 58 %. So the weight is expanded about the indexer's omega, not evaluated at it: its first order is
linear in the population's first moment (:eq:`rf-window`, with the window a box), and only the remainder is bounded,
with :math:`e` added to the spread in :math:`\kappa_w` (:eq:`rf-window-norms`; the numbers are
``tests/theory/test_refiner.py::test_window_beam_numbers``).

Misplacement, and maps accurate to a voxel
------------------------------------------

The moment model's error has a plain form. Weighting a photon by the beam at its population's mean omega, instead of
at its own, is the same as moving its light across the ray, at the mean angle, by the voxel's move
(:eq:`rf-beam-motion`):

.. math::
    :label: rf-beam-misplace

    w_{bk}(\bar\omega + \delta) = P\big(\text{dty}_b - \text{dty}_v(\bar\omega) - m(\delta)\big), \qquad
    m(\delta) = -\zeta\sin\delta - \upsilon(\cos\delta - 1), \qquad |m| \le r|\delta| .

So the moment refiner is an exact tomography of each reflection's light, with every photon moved across the ray by
:math:`m(\delta)`: by about :math:`\zeta\delta`, with an rms of :math:`|\zeta| s_{kh} \le r\, s_{kh}` over the
population. This holds for a profile that does not turn with omega (a point or round voxel); a square voxel's
footprint also turns by :math:`\delta`, which moves its light by at most its half-diagonal times :math:`|\delta|`, far
less. Summed over the rows, the moved light is kept, up to the rows' ripple :math:`\sum_b P(\text{dty}_b - y)`, whose
relative amplitude is :math:`2T` at the dty step (:eq:`lim-transfer`): 0.057 when the beam's FWHM is the step.

**Proof:** ``tests/theory/test_refiner.py::test_beam_misplace`` (the weight as a moved profile; the ripple by
Poisson summation, and its number).

At the edge of a map :math:`N` steps across, scanned with the beam's FWHM :math:`c` steps wide, the sample's radius is
:math:`N/2` steps and :math:`\sigma_b = c/(2\sqrt{2\ln 2})` steps, so

.. math::
    :label: rf-beam-edge

    \kappa_{\text{edge}} = \frac{N\sqrt{2\ln 2}}{c}\, s = 1.18\,\frac{N s}{c}:

3532 :math:`s` (radians) for a 3000-step map at :math:`c = 1`, whatever the sample's size, because the beam is chosen
in proportion to it. At a fraction :math:`\rho` of the radius, :math:`\kappa = \rho\,\kappa_{\text{edge}}`.

**Proof:** ``tests/theory/test_refiner.py::test_beam_edge``

A map meant as an image, accurate to a voxel, needs the light moved by less than a step. This is the tomographic
sampling criterion, a standard result: at radius :math:`r`, a turn of more than step / :math:`r` moves a point by more
than a resolution element. Here the turn is not the spacing between projections but the spread of angles within one:
a population that diffracts over an omega range :math:`s` is projected over that range of angles, and its light is
smeared across the ray by :math:`r s`, as in continuous-rotation tomography. With the rms move :math:`r s` against one
step:

.. math::
    :label: rf-beam-voxel

    r\, s_{kh} \le \text{step}
    \iff \kappa_{kh} \le \frac{\text{step}}{\sigma_b} = \frac{2\sqrt{2\ln 2}}{c}
    \iff s_{kh} \le \frac{2}{N\rho}:

:math:`\kappa \le 2.35` at :math:`c = 1` and :math:`r_f = 0`, against :math:`\kappa \ll 1` for a bias of
:math:`10^{-4}` rad (:eq:`rf-beam-first`). On a 3000-step map, :math:`s \le` 0.038°, 0.076°, 0.15° and 0.38° at the
edge, :math:`R/2`, :math:`R/4` and :math:`R/10`. A voxel split equally between two parts whose omega offsets differ by
0.5° has :math:`s = 0.25°`, and its light is spread over :math:`\pm 6.5\rho` steps across the ray.

**Definition:** the condition for a map accurate to a voxel, as an rms move of one step; the equivalences and numbers
are ``tests/theory/test_refiner.py::test_beam_voxel``.

What is particular to diffraction is the source of the spread: the sample's own orientations, not the scan. Two
things the criterion does not say. The move is a different component of the spread in each reflection, along a different
direction, so the reflections do not agree on where the light went. That disagreement is a misfit that varies from
voxel to voxel, and it reaches the weak combinations amplified by up to :math:`1/\sin\theta` (:eq:`rf-amplify`). And
that the solved map then looks blurred by about the move is argued, not derived: the move is exact, its effect through
the solve is not written out.

The instrument
--------------

By (A4), a photon's measured vector is :math:`\hat{\vec{g}} = s(\vec{g} + \vec{D})`. The scale :math:`s =
\lambda/\lambda_0` (the wavelength) and the shift :math:`\vec{D}` (the incoming wavevector less its mean) are
independent of :math:`\vec{g}`, with :math:`\operatorname{E}[\vec{D}] = 0`. Then, exactly for this model of the
measurement,

.. math::
    :label: rf-instrument

    \operatorname{E}[\hat{\vec{g}}] = \operatorname{E}[s]\operatorname{E}[\vec{g}], \qquad
    \operatorname{E}|\hat{\vec{g}}|^2 = \operatorname{E}[s^2]\left(\operatorname{E}|\vec{g}|^2 + \operatorname{E}|\vec{D}|^2\right).

The model leaves one thing out: a photon from another incoming direction or wavelength diffracts at a slightly
different omega, while the statistic turns every photon back by its frame's centre, a rotation about the axis
correlated with :math:`\vec{D}`. Its mean is zero to first order; its second order is not bounded here.
Each is a factor and an offset common to every population: a scale fixed by calibration, or left free as one number
for the whole map (:eq:`lim-common`: it biases only region means, like :math:`d_0`). The offset is common per
reflection, not per ring's strain: read as a strain it is :math:`\operatorname{E}|\vec{D}|^2/(2|\vec{g}|^2)`, about
:math:`10^{-6}` at ID11's convergence.

**Proof:** ``tests/theory/test_refiner.py::test_instrument_independent``

The independence holds because every sub-volume rotates through the whole spectrum and every incoming direction:
the frames integrate the rotation, so a region holding all of a population's frames in a reflection samples them
all. The detector's displacement enters through :math:`\hat{\vec{g}}(\vec{x}_p)` at the displaced position. Its mean
is zero (the point spread, by definition) or calibrated (the sensor's), and its second moments give a term
:math:`\tfrac{1}{2}\operatorname{tr}(\matr{H}_f \matr{\Sigma}_e)`, with :math:`\matr{H}_f` the feature's Hessian
on the detector. For a feature of the detector radius :math:`\rho` alone, such as :math:`|\vec{g}|^2 =
(2/\lambda^2)(1 - L/\sqrt{L^2 + \rho^2})` on a detector normal to the beam at distance :math:`L`, the Hessian's
eigenvalues are :math:`f''` (radial) and :math:`f'/\rho` (tangential), so

.. math::
    :label: rf-displacement

    \tfrac{1}{2}\left(f''\sigma_r^2 + \frac{f'}{\rho}\sigma_t^2\right) = f\,\frac{\sigma_r^2 + \sigma_t^2}{\rho^2}\,
    \big(1 + O(\rho^2/L^2)\big):

:math:`5.7 \times 10^{-6}` of :math:`|\vec{g}|^2` for a point spread of 0.5 px² per axis at :math:`\rho = 420` px.
It is the same for every population at one place on the detector, but not one number for the map: it goes as
:math:`1/\rho^2`, so it differs from ring to ring (:math:`5.7 \times 10^{-5}` at :math:`\rho = 132` px, Si 111 at
72 keV and 180 mm). As one scale (:eq:`lim-common`) it would read as a strain varying with the ring, which an
incomplete set of reflections turns into a deviatoric strain. It is known from the point spread and the sensor, so
it is computed per cell and subtracted.

**Proof:** ``tests/theory/test_refiner.py::test_displacement_common_term``

**Parallax.** :math:`\hat{\vec{g}}_p` is computed from the lab origin. A photon from a voxel at :math:`\vec{x}_v`
reaches the cell that the origin's ray :math:`\Pi_v(\vec{g})` would. :math:`\Pi_v` is a known smooth map, the
identity plus :math:`O(|\vec{x}_v|/L)`, with :math:`L` the detector's distance. Expanded about
:math:`\vec{g}_0`, :math:`\operatorname{E}[f(\Pi_v(\vec{g}))]` is linear in :math:`\matr{Y}^{(1)}` and
:math:`\matr{Y}^{(2)}` with known coefficients. The remainder is the third order: :math:`|\vec{x}_v|/L` times the
spread squared.

The linear model and its estimator
----------------------------------

Regions and features are stacked into one vector :math:`\vec{T}`, and the populations' moments (:eq:`rf-moments`)
into :math:`\vec{Y}`. By (A1)-(A5) and :eq:`mom-raysum`, the expected statistic of a region holding all of its
populations' light is a ray sum:

.. math::
    :label: rf-linear

    \vec{T} = \matr{G}\vec{Y} + \vec{\Delta} + \vec{\xi}, \quad \operatorname{E}[\vec{\xi}] = 0;
    \qquad
    \hat{\vec{Y}} = \matr{A}\vec{T},\ \matr{A}\matr{G} = \matr{I}
    \ \Rightarrow\
    \operatorname{E}[\hat{\vec{Y}}] - \vec{Y} = \matr{A}\vec{\Delta},\quad
    |(\matr{A}\vec{\Delta})_i| \le \sum_j |A_{ij}|\,\bar\Delta_j .

:math:`\matr{G}` is built from geometry alone: :math:`a_{bk}|F_h|^2 A_{kh}`, the powers of :math:`\vec{g}_0` and
the parallax coefficients. :math:`\vec{\Delta}` collects everything (A1)-(A5) do not make linear: the cut, the group
rule, the pixels' binning, light outside the region, and the beam's weight within each population's omega extent
(:eq:`rf-beam-taylor`, :eq:`rf-beam-first`), each bounded below by :math:`\bar\Delta_j`. The identity
holds for any distribution of the noise :math:`\vec{\xi}`: the noise biases nothing. :math:`\matr{A}` is any left
inverse, typically weighted least squares; its weights change efficiency, never the identity (:eq:`ref-bias`). The
residuals :math:`\vec{e} = (\matr{I} - \matr{H})\vec{T}`, :math:`\matr{H} = \matr{G}\matr{A}`, have
:math:`\operatorname{E}[\vec{e}\vec{e}^T] = (\matr{I} - \matr{H})(\matr{\Sigma} + \vec{\Delta}\vec{\Delta}^T)
(\matr{I} - \matr{H})^T`.

**Proof:** ``tests/theory/test_refiner.py::test_linear_estimator``

**Cited:** the linear model of a ray's mean diffraction vector in the nine components of :math:`\matr{U}\matr{B}`,
and its strain counterpart in the six of :math:`\varepsilon`, and their factorisation into scalar tomographic
projections followed by diagonal weights (the Miller indices, or the strain's directional cosines, over the path
length), so that the operator and its adjoint are never assembled [Henningsson2023]_. :eq:`rf-linear` is that model
with three changes. Its unknowns are volume integrals, fitted from unnormalised sums of recorded values together with
the counts, not volume averages over a path length; so it stays linear where density, beam or absorption vary along
the ray. Its strain is read from :math:`|\vec{g}|^2` per cell (:eq:`rf-invariant`), not from the centroid by a Taylor
expansion that needs the mosaicity to be moderate (:eq:`ref-spread-mean` gives the bias). And its cells are divided by
their own Lorentz and polarisation factors (:eq:`rf-weight`). The factorisation carries over unchanged: :math:`\matr{G}`
is a sum of scalar projections, one per component of each moment, weighted by powers of :math:`\vec{g}_0`. Their
demonstration regularises with a smooth radial basis, which removes the voxel grid's aliases (:eq:`rf-discrete`), and
generates its data with the model itself, so that no misfit reaches the weak directions (:eq:`rf-amplify`); anri does
neither (AGENTS.md rules out basis-function priors and coupling between voxels), so it reports each voxel's error bar
and bias bound instead (:eq:`rf-linear`).

The model is linear in the unknowns. No linearisation in the deformation is made, except the beam's weight across
each population's omega extent and about the indexer's mean omega: expanded to first order (:eq:`rf-window`) and
bounded beyond it (:eq:`rf-beam-taylor`). What stays non-linear is where
each soft box sits and how wide it is, functions of the indexer's populations. They are fixed once, from the
indexer, and never re-made from the refiner's own estimates. Re-making them would choose the weights from the data
being fitted, which voids the selection bound (:eq:`rf-sandwich`) and the background's unchosen complement
(:eq:`rf-background`).

**Regions and soft boxes.** The chapter's first statistic was a hard box per population, merged with every box it
meets into a region, so that each region holds all of its populations' light (:eq:`rf-forced`). In a deformed sample
those regions join along whole rings (:eq:`rf-coverage`), so the method uses soft boxes instead
(:ref:`theory_refiner_windows`). Hard boxes and regions remain below where a lemma is stated for them, and a hard box
is a soft box with an indicator for its weight. Which voxel along a ray holds which part of the light is never decided
within a box. It is decided by the tomography: by the same populations' boxes in other rows and other reflections.

What a soft box estimates: each population's own moments, :math:`V_k`, :math:`\matr{Y}^{(1)}_k` and its metric
(:eq:`rf-moments`), the same for every width. The width changes only the remainder and the noise. Light no
population's soft box weights is recorded in cells it does not reach; it is reported, never fitted.

The pixels
----------

The data are binned, so :math:`\hat{\vec{g}}_p` is the cell's centre, not the photon's position: a rounding
:math:`u = \operatorname{round}(x) - x` per photon and axis. Under (A5), a spot's characteristic function is
:math:`\chi = \chi_{\text{psf}}\,\chi_\nu` with :math:`|\chi_\nu| \le 1`, so for any spot,

.. math::
    :label: rf-alias-bound

    |\operatorname{E}[u]| \le \min\left(\tfrac{1}{2},\ \sum_{k \ge 1} \frac{|\chi_{\text{psf}}(2\pi k)|}{\pi k}\right),
    \qquad |\operatorname{E}[\sin 2\pi k x]| \le |\chi(2\pi k)|,

from the sawtooth's series (:eq:`det-pixel-moments`), symmetric or not. It is the general form of :eq:`ref-alias`, which
is the error of one wrongly shaped model. The bound is 0.0676 px for the measured point
spread (a core of 0.25 px holding 72 %, a wing of 1.3 px). A feature's first-order binning error is its gradient times
:math:`\operatorname{E}[u]`, and :math:`\bar\Delta` takes it per region with the gradient's largest value there.

**Proof:** ``tests/theory/test_refiner.py::test_alias_bound_any_spot`` (the bound; asymmetric spots, the point spread
convolved with exponentials of either sign, against their cells' masses).

A cell :math:`a` pixels wide across the ring is one pixel of a coarser grid, on which the point spread's
characteristic function at :math:`2\pi k` per cell is :math:`\chi_{\text{psf}}(2\pi k/a)` per pixel. In strain the
rounding moves :math:`|\vec{g}|` with the ring's radius :math:`\rho` (pixels, :math:`\tan 2\theta = \rho\,\text{px}/L`):

.. math::
    :label: rf-alias-wide

    |\operatorname{E}[u]| \le a\,\min\Big(\tfrac{1}{2},\ \sum_{k \ge 1}\frac{|\chi_{\text{psf}}(2\pi k/a)|}{\pi k}\Big),
    \qquad
    \varepsilon_{\text{alias}} = \frac{\sin\theta(\rho + |\operatorname{E}[u]|)}{\sin\theta(\rho)} - 1
    \approx \frac{|\operatorname{E}[u]|}{\rho}:

0.0676 px for a pixel and 0.414 px for a merged shared pixel (:math:`a = 2`, :eq:`rec-shared`). For Si at 72.24 keV,
180 mm and 75 µm pixels the pixel's bound is :math:`5.1 \times 10^{-4}` in strain on 111 (:math:`\rho = 132` px) and
:math:`1.3 \times 10^{-4}` on 620 (:math:`\rho = 487` px); a shared pixel's is :math:`3.1 \times 10^{-3}` on 111. These
are worst cases, reached by the sharpest spots, where :math:`\kappa` is smallest. So a sharp population is where the
bias bound, not the error bar, sets what is determined. A window can fade out over the shared pixels' columns
(:eq:`rf-fade`), at the cost of their light.

**Proof:** ``tests/theory/test_refiner.py::test_alias_wide`` (the rescaled bound at :math:`a = 1, 2`; the strains
from Bragg's law; the small-angle form within 5 %).

**Omega.** Frames bin omega as pixels bin the detector, and (A6) does for omega what (A5) does for the pixels. With
no lattice rotation, :eq:`ps-omega` gives a reflection's omega shift as three independent terms, so the instrument's
omega kernel has variance

.. math::
    :label: rf-omega-kernel

    v(\eta, \theta) = \sigma_h^2 + \sigma_v^2\cot^2\eta + \sigma_\lambda^2\,\frac{\tan^2\theta}{\sin^2\eta}
    \quad (\text{radians}^2), \qquad
    N(0, v) = N(0, v_{\text{lo}}) * N(0, v - v_{\text{lo}}),

with :math:`\sigma_h`, :math:`\sigma_v` the horizontal and vertical convergence and :math:`\sigma_\lambda` the
bandwidth. A lower variance :math:`v_{\text{lo}} \le v` is still a factor of the kernel, so the low end of the
measured widths can be used safely.

**Proof:** ``tests/theory/test_refiner.py::test_omega_kernel_variance``

**Which floor is a factor.** A Gaussian is a factor only of kernels that are positive everywhere:

.. math::
    :label: rf-omega-factor

    k = N(0, v_{\text{lo}}) * \nu,\quad \nu \ge 0,\quad \int d\nu = 1
    \ \Rightarrow\ k(x) = \int \varphi_{v_{\text{lo}}}(x - y)\, d\nu(y) > 0 \ \text{ for every } x, \qquad
    |\chi_k(t)| = |\chi_{\text{lo}}(t)|\,|\chi_\nu(t)| \le |\chi_{\text{lo}}(t)|.

So a part of the kernel with compact support, such as a top-hat aperture (planar lenses, nearly transparent across
their aperture) or a bandwidth profile with steep edges, has no Gaussian factor. The kernel then has one only through
its other parts (the source's size, a CRL's absorption apodisation), and only of those parts' variance. A Gaussian
fitted to the whole kernel returns about its total variance, which is not a factor when the rest is not Gaussian: the
unsafe direction for (A6), as the tails are (:eq:`rf-si-tails`). So :math:`v_{\text{lo}}` is the variance of the parts
that are Gaussian, from the optics. Alternatively, :eq:`rf-omega-bound` takes the characteristic function of any
measured factor in place of :math:`e^{-2\pi^2k^2r^2}`. Which parts of ID11's kernel are Gaussian, for each optic, is
the maintainer's to say.

**Proof:** ``tests/theory/test_refiner.py::test_omega_factor`` (a Gaussian convolved with any positive atoms is
positive; a top-hat vanishes; the characteristic functions multiply, and :math:`|\chi_\nu| \le 1`).

With :math:`r = \sqrt{v_{\text{lo}}}/h` the floor's sd in frames, :eq:`rf-alias-bound` in frames gives

.. math::
    :label: rf-omega-bound

    |\operatorname{E}[\omega_j - \omega]| \le h\,\min\Big(\tfrac{1}{2},\ \sum_{k \ge 1} \frac{e^{-2\pi^2k^2r^2}}{\pi k}\Big):
    \quad 0.5,\ 0.355,\ 0.151,\ 0.054,\ 0.0023 \text{ frames at } r = 0.05,\ 0.1,\ 0.2,\ 0.3,\ 0.5.

**Proof:** ``tests/theory/test_refiner.py::test_omega_floor_table``

The guarantee is useful once the instrument alone spreads every peak over 0.2-0.3 of a frame. At ID11 with 0.05°
frames, the bandwidth gives 0.012 frames at :math:`|\sin\eta| = 1` and 0.058 at 0.2 (3e-4 FWHM, :math:`\tan\theta =
0.08`), and horizontal convergence of :math:`8 \times 10^{-5}` rad gives 0.092. So the bound pins omega near
:math:`\eta = 0` and 180°, where vertical convergence times :math:`|\cot\eta|` widens the kernel. Elsewhere sharp
peaks keep a worst case of about a third of a frame. Finer frames shrink it in proportion. The bound concerns only the
rotation about the axis: it does not touch :math:`|\vec{g}|^2` (:eq:`rf-invariant`), nor the rotations that move a peak
along or across the ring. Over :math:`M` reflections whose sub-frame positions are independent and uniform, the errors
have mean 0 and rms at most :math:`h/\sqrt{12}`, so a voxel's rotation about the axis is off by :math:`h/\sqrt{12M}` in
rms. The guarantee stays the worst case, because the positions are set by the geometry, not drawn.

**The sawtooth, modelled for narrow populations.** The bound is the absolute value of a series whose signed sum is
known wherever the omega profile is. A cell is read at its frame's centre, so a photon diffracting at :math:`\omega`
is seen at :math:`R_z(u)\vec{g}`, with :math:`u(\omega) = \omega - \omega_c(\omega) \in [-h/2, h/2)` its offset from
the centre :math:`\omega_c` of its frame: a sawtooth of period :math:`h`. With :math:`\bar x` the population's mean
omega in the reflection measured from a frame centre of its row, and its profile the kernel's floor (a Gaussian of
variance :math:`v_{\text{lo}}`, (A6), :eq:`rf-omega-kernel`) convolved with the rest, :math:`q` (the kernel beyond its
floor, the population's own spread; mean 0, sd :math:`s_q`):

.. math::
    :label: rf-omega-saw

    u(x) = \frac{h}{\pi}\sum_{k \ge 1}\frac{(-1)^{k+1}}{k}\sin\frac{2\pi k x}{h}, \qquad
    \operatorname{E}[u] = \frac{h}{\pi}\sum_{k \ge 1}\frac{(-1)^{k+1}}{k}\,
    e^{-2\pi^2k^2v_{\text{lo}}/h^2}\,\operatorname{Im}\!\big[\chi_q(2\pi k/h)\,e^{2\pi i k\bar x/h}\big],

    \Big|\operatorname{E}[u] - \frac{h}{\pi}\sum_{k \ge 1}\frac{(-1)^{k+1}}{k}e^{-2\pi^2k^2v_{\text{lo}}/h^2}
    \sin\frac{2\pi k\bar x}{h}\Big| \le \frac{h}{\pi}\sum_{k \ge 1}\frac{e^{-2\pi^2k^2v_{\text{lo}}/h^2}}{k}
    \min\Big(2,\ \frac{2\pi^2k^2s_q^2}{h^2}\Big).

The model takes :math:`q` as a point (:math:`\chi_q = 1`): the second sum, the population's binning offset, known from
its mean omega, the row's frames and the kernel's floor. The last line bounds what that leaves, since
:math:`|\chi_q(t) - 1| \le t^2s_q^2/2` for a profile of mean 0. A population is narrow, and its sawtooth modelled, where
that bound is small against the offset; elsewhere the bound stands, as before. The offset turns the population's
light about the rotation axis, so its first moment gains :math:`V\operatorname{E}[u]\,\hat{\vec{z}}\times\bar{\vec{g}}`
in every feature, and its window coefficient is taken at the binned mean :math:`R_z(\operatorname{E}[u])\bar{\vec{g}}`.
Both use the current mean (:eq:`rf-mean-omega`), so the model stays linear in the moments. The beam's weight stays at
the true omega: binning moves no photon across the ray. :math:`|\vec{g}|^2` is unchanged (:eq:`rf-invariant`).
Replacing :math:`\operatorname{E}[R_z(u)\vec{g}]` by :math:`R_z(\operatorname{E}[u])\vec{g}` leaves at most
:math:`\operatorname{E}[u^2]/2 \le h^2/8` of :math:`|\vec{g}|`: :math:`5.9 \times 10^{-7}` at 0.125° frames.

**Proof:** ``tests/theory/test_refiner.py::test_omega_saw`` (the sawtooth's Fourier coefficients; a Gaussian's
damping of each sine; :math:`|e^{iy} - 1 - iy| \le y^2/2`, by :math:`e^{iy} - 1 - iy = i\int_0^y (e^{it} - 1)\,dt`
and :math:`|e^{it} - 1| = 2|\sin(t/2)| \le |t|`; the rotation's second order; the number).

**Measured:** on the cell bed (0.125° frames, an instrument-limited kernel), the truth's first-moment misfit along
:math:`\hat{\vec{z}}\times\vec{c}` fell from 110 to 24 with the binning offset at each source's true omega, against a
counting noise of about 25, and nothing else changed; the offsets' rms was 0.0362°, :math:`h/\sqrt{12}` = 0.0361°.

**The offset moves with the mean.** :eq:`rf-omega-saw` takes :math:`\bar x` at the current mean, and the model at
that mean is linear in the moments. But :math:`\bar x` is itself the population's mean omega, which the fit moves, and
:math:`\operatorname{E}[u]` changes with it at first order. With the floor's Gaussian alone (:math:`\chi_q = 1`), the
recorded mean omega :math:`M(\bar x) = \bar x - \operatorname{E}[u](\bar x)` has slope

.. math::
    :label: rf-omega-slope

    M'(\bar x) = 1 - \kappa(\bar x), \qquad
    \kappa = \frac{d\operatorname{E}[u]}{d\bar x} = 2\sum_{k \ge 1}(-1)^{k+1}e^{-2\pi^2k^2v_{\text{lo}}/h^2}
    \cos\frac{2\pi k\bar x}{h} = \frac{\operatorname{Cov}(\omega, u)}{v_{\text{lo}}}, \qquad
    1 - \kappa = h\sum_n \varphi_{v_{\text{lo}}}\big(\bar x - (n + \tfrac{1}{2})h\big) \ge 0,

:math:`\kappa` being :eq:`rf-bin-cov`'s, by Stein's identity. The slope is :math:`h` times the light's density at the
frames' edges: 1 for light wider than a frame, nearly 0 for light narrower than a frame and away from an edge, where
the recorded mean is the frame's centre wherever the mean sits in the frame.

**Proof:** ``tests/theory/test_refiner.py::test_omega_slope`` (differentiate the series, Stein's identity and the
periodised Gaussian's Fourier coefficients), ``tests/theory/test_refiner.py::test_omega_slope_code`` (the series
against the density at the edges).

**Code:** :func:`anri.refine.boxes.binning_moments` (:math:`\kappa`).

**Truncation of the frame series.** For :math:`\alpha=2\pi^2 v/h^2`, after :math:`K` harmonics put
:math:`m=K+1`. The mean in units of :math:`h`, second moment in units of :math:`h^2`, slope and their
first derivatives in :math:`\bar x/h,v/h^2` have tails bounded by :math:`4\pi^2` times

.. math::
    :label: rf-frame-tail

    \sum_{j\ge m}j^2e^{-\alpha j^2}
       \le \frac{m^2e^{-\alpha m^2}}{1-r},\qquad
    r=(1+1/m)^2 e^{-\alpha(2m+1)}<1 .

Successive terms have ratio at most :math:`r`. The private iteration uses :math:`K=64` and requires
:math:`\alpha m^2\ge64` at each crossing, making the scaled tail smaller than a double precision ulp at
one. The variance follows by subtracting the squared mean. The bound concerns truncation only.
The Fourier series integrate over complete frames on a uniform grid. In this experiment dty is constant
within each row and the beam is evaluated at the mean crossing as in :eq:`rf-mean-omega`. Moving rows
and irregular frame widths are outside this iteration's domain.

**Proof:** ``tests/theory/test_refine_iteration.py::test_frame_tail`` (coefficient derivatives, geometric
majorant and its value at the limiting floor).

**Which moves change the offset.** Work in radians. At a simple Ewald crossing let :math:`\vec{a} =
\matr{R}_A^T\hat{\vec{z}}`, :math:`\vec{t} = \vec{a}\times\vec{g}` and :math:`\vec{b} =
\matr{R}(\omega)^T\vec{k}_{\rm in}+\vec{g}`, the outgoing wavevector in the sample frame. Differentiate
:eq:`dif-ewald`, using :eq:`frm-reduce`. Both the vector and the angle move. Write :math:`T_u` for a turn about
:math:`\vec{a}` by the mean offset :math:`u` of :eq:`rf-omega-saw`. Locally hold the unturned displacement
:math:`\vec{p}` (parallax and the mean correction of :eq:`rf-bin-cov` in that frame) and kernel fixed. Then

.. math::
    :label: rf-omega-response

    \vec{b}^T(d\vec{g}+\vec{t}\,d\omega)=0,\qquad
    d\omega=-\frac{\vec{b}^T d\vec{g}}{\vec{b}^T\vec{t}},\qquad
    \vec{l}=T_u(\vec{g}+\vec{p}),\qquad
    d\vec{l}=\matr{J}\,d\vec{g},\quad
    \matr{J}=T_u-\kappa\,(\vec{a}\times\vec{l})\frac{\vec{b}^T}{\vec{b}^T\vec{t}}.

A pure turn :math:`d\vec{g}=\vec{t}\,d\alpha` gives :math:`d\omega=-d\alpha`. For a dilation
:math:`d\vec{g}=\vec{g}\,ds`, :math:`\vec{b}^T\vec{g}=|\vec{g}|^2/2` by diffraction. The orthogonal projection
onto :math:`\vec{t}` would miss this shift entirely. For zero displacement the determinant of :math:`\matr{J}`
is :math:`1-\kappa`. At a plateau with zero slope the null space is precisely the turn, and the two directions
perpendicular to :math:`\vec{b}` are carried through by :math:`T_u`. At a tangent crossing
:math:`\vec{b}^T\vec{t}=0` there is no such derivative. The clipped edge of :eq:`dif-omega` is outside this model.

**Proof:** ``tests/theory/test_refiner.py::test_omega_response`` (from the Ewald condition).

For the local linear solve put :math:`\vec{m}=\vec{y}-V\vec{g}`, :math:`\vec{y}=\matr{Y}^{(1)}\vec{g}`,
:math:`q=\vec{g}^T\matr{Y}^C\vec{g}` in the current reference. In :eq:`rf-window` use

.. math::
    :label: rf-read-response

    \begin{aligned}
    T[1]&=V,\qquad T[\vec{x}-\vec{c}]=V(\vec{l}-\vec{c})+\matr{J}\vec{m},\\
    T[|\vec{x}|^2-|\vec{c}|^2]&=q-V|\vec{g}|^2+V(|\vec{l}|^2-|\vec{c}|^2)
        +2(\vec{l}^T\matr{J}\vec{m}-\vec{g}^T\vec{m}),\\
    d\chi[\vec{m}]&=w\,\nabla\phi(\vec{l})^T\matr{J}\vec{m}
       +\phi(\vec{l})\,\nabla w(\vec{g})^T\vec{m}.
    \end{aligned}

Here :math:`T` denotes the population's unweighted feature integrals before :eq:`rf-round`'s scaling. In the
metric the last term is exactly :math:`2\vec{p}^T\vec{m}` since :math:`\vec{l}^T(\vec{a}\times\vec{l})=0`.
Thus binning cannot change the measured length. The window follows the recorded light, the beam the actual
diffraction. The derivative acts on the **centred** moment even for strain. The kernel term in :eq:`rf-kernel`
still enters on :math:`V`. These are local coefficients, with the variation of the kernel and displacement
omitted in this linear solve. A step crossing a frame edge may have a large remainder. Re-evaluate the model
at the fitted means before judging the change in misfit.

**Proof:** ``tests/theory/test_refiner.py::test_omega_response`` (implicit differentiation, null space, window
product and metric), ``tests/theory/test_refiner.py::test_omega_response_code`` (two branches, tilted scan and
independent feature sums).

**Code:** :func:`anri.refine.boxes._response`, :func:`anri.refine.model._pair`.

**Measured:** on the undeformed phantom (widen 2), starting at exact orientations and a lattice off by
:math:`10^{-4}`, the mean omegas were off by 0.0084° rms against a floor of 0.0067° and 0.05° frames. One solve
without the slope gave :math:`\chi^2` 410 per statistic and strain errors of 480-2200e-6 (37-114e-6 at the
truth). With the offset, read position and kernel at true omegas the values were 1.215 and 67-135e-6.
The former orthogonal projection onto :math:`\vec{t}` gave 115 and 320-1450e-6.

**A mean known only to its error.** Beyond that scale the offset is not known, and the model should not claim it. Let
the mean omega be off by :math:`\delta \sim N(0, e^2)`, with :math:`e` the current error of the population's mean
(the indexer's at the start). By :eq:`rf-omega-saw`'s damping of each sine,

.. math::
    :label: rf-omega-mean-error

    \operatorname{E}_\delta\operatorname{E}[u](\bar x + \delta) = \operatorname{E}[u]\big|_{v_{\text{lo}} + e^2}, \quad
    \operatorname{E}_\delta\kappa = \kappa\big|_{v_{\text{lo}} + e^2}, \quad
    \operatorname{Var}_\delta\operatorname{E}[u] = \sum_{k,l} \frac{b_kb_l}{2}\Big[\cos(k - l)\theta\,
    c_{k-l} - \cos(k + l)\theta\, c_{k+l}\Big] - \big(\operatorname{E}_\delta\operatorname{E}[u]\big)^2,

with :math:`b_k = (h/\pi)(-1)^{k+1}e^{-2\pi^2k^2v_{\text{lo}}/h^2}/k`, :math:`\theta = 2\pi\bar x/h` and
:math:`c_m = e^{-2\pi^2m^2e^2/h^2}`. An uncertain mean is a wider light for the offset's mean and slope. What is left
is noise on the first moment's turn about the axis, :math:`V\,\delta\operatorname{E}[u]\,\vec{t}`, added to that
window's covariance: :math:`T_0^2\operatorname{Var}_\delta\operatorname{E}[u]\,\vec{t}\vec{t}^T/|\vec{c}|^2` in the first
moments' features (radians), with :math:`T_0`, the window's own count, standing for its population's light there.
With :math:`e` the indexer's error, many times the floor, the offset is averaged away and the turn about the axis is
down-weighted where the light sits inside a frame. It is then measured where the light crosses frames, and from the
sub-frame positions of many reflections (:math:`h/\sqrt{12M}`, as above). Each outer step sets :math:`e` from the
step the mean just took, and as the means settle each window's sawtooth is modelled again. Nothing couples voxels:
:math:`e` is each population's own.

**Proof:** ``tests/theory/test_refiner.py::test_omega_mean_error`` (product to sum; a Gaussian's characteristic
function, symbolic; the damping in :math:`e`), ``tests/theory/test_refiner.py::test_omega_mean_error_code`` (the code
against the variance integrated at 30 digits).

**Code:** :func:`anri.refine.boxes.binning_spread`, :func:`anri.refine.boxes.boxes` (``mean_error``).

**The turn about the axis, searched.** With the offset averaged, a solve pins a population's turn about the axis only
by the sub-frame positions of its reflections, :math:`h/\sqrt{12M}` at best, and the iteration then cannot bring the
means within :math:`\sqrt{v_{\text{lo}}}`, where :eq:`rf-omega-slope` holds (measured below). That one unknown carries
most of the error, and it can be searched exactly, one population at a time. Let :math:`\matr{R}(q) =
\matr{R}_L\matr{R}_z(q)\matr{R}_A` turn the sample into the lab (:eq:`frm-reduce`), :math:`\hat{\vec{a}}` be the axis
as above, and :math:`\matr{T}_\delta =
\matr{R}_A^T\matr{R}_z(\delta)\matr{R}_A` the turn by :math:`\delta` about it. Turn population :math:`k` by
:math:`\matr{T}_\delta` and hold every other unknown and population:

.. math::
    :label: rf-turn-search

    \matr{R}(\omega - \delta)\,\matr{T}_\delta = \matr{R}(\omega), \qquad
    \big(\matr{Y}^{(1)}, \matr{Y}^{(C)}, \vec{g}_0\big) \to
    \big(\matr{T}_\delta\matr{Y}^{(1)}\matr{T}_\delta^T,\ \matr{T}_\delta\matr{Y}^{(C)}\matr{T}_\delta^T,\
    \matr{T}_\delta\vec{g}_0\big) \ \Rightarrow\ (V, \vec{y}, q) \to (V, \matr{T}_\delta\vec{y}, q),

    \Delta\chi^2_k(\delta) = \sum_i \Big|\vec{r}_i - \matr{L}_i\sum_{j \in k}\big[\vec{t}_{ij}(\delta) -
    \vec{t}_{ij}(0)\big]\Big|^2 - |\vec{r}_i|^2.

First, every reflection of the turned population diffracts at :math:`\omega - \delta` with the same scattering vector
in the lab. So it lands on the same pixel, up to the voxel's own move :math:`|\vec{x}|\delta` between the two omegas
(parallax, as in :eq:`rf-window`). Second, its light :math:`\matr{F}\vec{g}_0` turned is
:math:`(\matr{T}_\delta\matr{F}\matr{T}_\delta^T)(\matr{T}_\delta\vec{g}_0)`, so its reflections see the same
:math:`V` and :math:`q` and a turned :math:`\vec{y}`. Third, :math:`\vec{r}_i` is window :math:`i`'s whitened residual
and :math:`\matr{L}_i` its whitener (:func:`anri.refine.solve.whiteners`, without :eq:`rf-omega-mean-error`'s spread).
:math:`\vec{t}_{ij}(\delta)` is population :math:`k`'s contribution through its window :math:`j`
(:func:`anri.refine.model.apply`'s pair term), with that window's binning offset, slope, read position and kernel
taken at :math:`\omega - \delta` from :eq:`rf-omega-saw` at the floor alone (no :math:`e`), its beam weight at the new
omega, and its read Jacobian, kernel and coupling turned by :math:`\matr{T}_\delta`. The sum over :math:`j` sits
inside the norm, so two windows of :math:`k` reaching one window both count: :math:`\Delta\chi^2_k` is exactly the
change of :math:`\chi^2`.

:math:`\Delta\chi^2_k` is flat where the light sits inside its frames and steps over :math:`\sqrt{v_{\text{lo}}}`
where it crosses an edge, so a gradient sees nothing on a plateau. It is evaluated on a grid over :math:`\pm 3e`
(:math:`e` the probes' sd of the turn, :eq:`rf-probe-cells`) with a step of at most :math:`\sqrt{v_{\text{lo}}}/2`,
then again ten times finer about the least value. The population moves to the least value, and its new :math:`e` is
half the span of the union of coarse and fine samples within one of the minimum, floored at half a fine
step for grid resolution. This set contains its minimiser even when every coarse sample is outside. A set
touching the search limit is flagged. This conditional width with the other populations held has no claim to
marginal coverage. Changes for different populations sharing windows cannot be added without cross terms. The next solve fits all unknowns again from these means: the search only chooses
where each population is expanded. It is not a prior, and nothing couples voxels: each population is searched alone,
against the same :math:`\chi^2`, with the others at their current values.

**Proof:** ``tests/theory/test_refiner.py::test_turn_search`` (the turn commutes with the scan's rotation, for any
:math:`\matr{R}_A`; the moments' map, symbolic for any orthogonal :math:`\matr{T}`; the square's expansion),
``tests/theory/test_refiner.py::test_turn_search_code`` (the code's :math:`\matr{T}_\delta` against the scan
rotation, and its turned moments against :math:`(V, \matr{T}\vec{y}, q)`).

**Code:** :func:`anri.refine.boxes.axis_turn`, :func:`anri.refine.boxes.turned`,
:func:`anri.refine.model.turn_unknowns`, :func:`anri.refine.model.change`.

**The three widths are determined by one Si rotation.** A peak narrower than a frame cannot show its own width in its
own frames. What shows the kernel is many reflections whose predicted omegas fall at different places in their
frames. Si's orientation is known after calibration far better than a frame, so each reflection's predicted position
:math:`\mu` within its frame is known. Two facts then decide it.

.. math::
    :label: rf-omega-identify

    \frac{\partial}{\partial v}\Big[\Phi\big(\tfrac{a}{\sqrt{v}}\big) - \Phi\big(\tfrac{b}{\sqrt{v}}\big)\Big]
    = -\frac{a\,\varphi(a/\sqrt{v}) + |b|\,\varphi(b/\sqrt{v})}{2v^{3/2}} < 0, \qquad
    \det\begin{bmatrix} 1 & c_1 & t_1(1 + c_1) \\ 1 & c_2 & t_1(1 + c_2) \\ 1 & c_1 & t_2(1 + c_1) \end{bmatrix}
    = (c_2 - c_1)(t_2 - t_1)(1 + c_1),

with :math:`a = \tfrac{1}{2} - \mu > 0 > b = -\tfrac{1}{2} - \mu` (in frames), :math:`c = \cot^2\eta` and
:math:`t = \tan^2\theta`. First, the share of a reflection's light in its own frame falls strictly with its kernel's
variance, so each reflection's frames determine its :math:`v`. That needs only some light outside the frame: zero
information comes only from a peak wholly inside it. Second, :math:`v = \sigma_h^2 + \sigma_v^2 c +
\sigma_\lambda^2 t(1 + c)` is linear in the three variances, and three reflections on two rings at two values of
:math:`\eta` determine them (the determinant). On one ring the third column is :math:`t` times the sum of the first
two, and the rank is 2 for any number of reflections. Bandwidth and convergence then cannot be told apart.

**Proof:** ``tests/theory/test_refiner.py::test_omega_identifiable`` (the derivative; the determinant; one ring's rank).

So 500 or more Si reflections on two or more rings determine the kernel, if their peaks are the kernel alone (the
tails below change that); the condition is the rings, not the count.
Only reflections within a few kernel widths of a frame's edge carry information. With a kernel of sd :math:`\sigma`
frames that is about a fraction :math:`6\sigma` of them, about 35 of 500 at :math:`\sigma = 0.012`: still many more
than three unknowns.

**How precisely.** A Si reflection's counts in its frames are Poisson with means :math:`N P_j(\mu, v)`. Its unknown
intensity :math:`N` costs nothing: the cross information with :math:`v` is :math:`\sum_j \partial_v P_j = 0`. Through
:math:`v_r = \vec{x}_r\cdot\vec{\vartheta}`, with :math:`\vec{\vartheta}` the three squared widths and :math:`\vec{x}_r =
(1, \cot^2\eta_r, \tan^2\theta_r/\sin^2\eta_r)/h^2`, the Fisher information on the widths is

.. math::
    :label: rf-si-fisher

    \matr{I}(\vec{\vartheta}) = \sum_r I_r\, \vec{x}_r\vec{x}_r^T, \qquad
    I_r = N_r \sum_j \frac{(\partial_v P_j)^2}{P_j},

exactly, from each reflection's own predicted position. Its inverse bounds the widths' covariance.

**Proof:** ``tests/theory/test_refiner.py::test_si_fisher``

For a kernel of sd :math:`s` frames, much narrower than a frame, only the nearer edge matters. At distance :math:`d`
from it, :math:`q = \Phi(-d/s)` spills over, :math:`\partial_v q = d\,\varphi(d/s)/(2s^3)`, and over reflections spread
evenly in :math:`d`,

.. math::
    :label: rf-si-narrow

    \overline{I_r} = \frac{N K}{2 s^3}, \quad K = \int_0^\infty \frac{z^2\varphi(z)^2}{\Phi(z)\Phi(-z)}\,dz = 1.10,
    \qquad
    \frac{\operatorname{sd}(s)}{s} = \frac{1}{\sqrt{2 M N K s}} \quad (M \text{ reflections}).

So the narrower the kernel, the more information each reflection gives on its variance, but the fewer reflections give
any: only those within a few :math:`s` of an edge, a fraction of about :math:`s`. That is why :math:`s` stays in the
relative precision. For :math:`M = 500` reflections of :math:`N = 10^4` photons it is 0.27 % at :math:`s = 0.012`
frames (the bandwidth's) and 0.099 % at 0.092 (the horizontal convergence's); 0.87 % at :math:`N = 10^3`. The limit
holds while the far edge is negligible, :math:`s \lesssim 0.15`. Beyond that, :eq:`rf-si-fisher` is summed in full.

**Proof:** ``tests/theory/test_refiner.py::test_si_fisher_narrow`` (the derivative; the change of variables
:math:`d = sz`; :math:`K`; the numbers).

The positions must be fitted with the widths, never taken as given. The frame masses are :math:`G(j - \mu, v)` with
:math:`G` even in its first argument, so :math:`G_x` is odd and :math:`G_v` even. The cross information between a
reflection's position and :math:`v` is therefore odd in :math:`\mu`. Over reflections spread symmetrically within their
frames it vanishes, so the Si orientation fitted jointly costs the widths nothing on average. Left unfitted, a position
error of sd :math:`\tau` adds :math:`\tau^2` to every :math:`v` (:eq:`rf-omega-kernel`: Gaussians convolve). That
raises the floor, the one unsafe direction for (A6). Si's orientation error after calibration, about the pixel
angle over :math:`\sqrt{M}`, is of the order of 0.02 frames at ID11. That is larger than the bandwidth's 0.012, so
fitting the positions jointly is necessary, not optional.

**Proof:** ``tests/theory/test_refiner.py::test_si_position_orthogonal``,
``tests/theory/test_refiner.py::test_si_position_number``

**Tails raise the floor.** Bright Si peaks have weak tails over 5-9 frames, most likely thermal diffuse scattering
(measured on undeformed Si, AGENTS.md). Write a reflection's light as a core, the Bragg peak through the kernel,
holding :math:`1 - \tau` of it, and a tail holding :math:`\tau`, of which a share :math:`t_o` lies outside the
reflection's own frame. With :math:`S(v)` the core's share outside its frame, the light outside the frame is

.. math::
    :label: rf-si-tails

    S_{\text{obs}} = (1 - \tau)S(v) + \tau t_o, \qquad S_{\text{obs}} - S(v) = \tau\,(t_o - S(v)), \qquad
    \frac{\hat v - v}{v} = \frac{\tau\,(t_o - S)}{v\,\partial_v S} + O(\tau^2), \qquad
    v\,\partial_v S = \tfrac{1}{2}z\varphi(z) \le \tfrac{1}{2}\varphi(1) = 0.121,

with :math:`z = d/s` in the narrow limit (:eq:`rf-si-narrow`). :math:`S` rises strictly with :math:`v`
(:eq:`rf-omega-identify`). A fit with the kernel alone solves :math:`S(\hat v) = S_{\text{obs}}`, so it returns
:math:`\hat v > v` whenever the tail lies outside the frame more than the core does, :math:`t_o > S(v)`. For a tail
spread over several frames that is always. It is the unsafe direction for (A6), and taking the low end of the fit's
uncertainty does not undo a bias. At the reflections that carry the most information (:math:`z = 1`, :math:`S =
\Phi(-1) = 0.159`), a tail of 1 % lying almost wholly outside the frame raises :math:`v` by 7.0 % (:math:`s` by
3.4 %). Elsewhere the rise is larger.

**Proof:** ``tests/theory/test_refiner.py::test_si_tails`` (the mixture; the implicit derivative; the maximum of
:math:`z\varphi(z)`; the numbers).

What the data give: for :math:`s \lesssim 0.15` frames the core puts less than :math:`\Phi(-1/0.15) = 1.3 \times
10^{-11}` of its light two or more frames from its own, so those frames hold tail alone and measure it. The tail's
light in the reflection's own frame and the one beside it is not measured. There it is mixed with the core's spill,
and telling them apart needs a model of the tail within one frame of the Bragg point: a shape. So the floor
:math:`v_{\text{lo}}` cannot be taken from a fit of the frame shares to the kernel alone. It must come from a fit
that includes the tails. Which tail model to use (a diffuse-scattering form near the Bragg point, or a bound from the
measured decay) is the maintainer's choice, not made here.

The cut
-------

No estimator can remove the cut's bias:

.. math::
    :label: rf-no-unbiased

    c \ge 1:\quad \nexists\, h \text{ with } \operatorname{E}\big[h(r_1, r_2, \dots)\big] = \sum_p f_p \lambda_p
    \text{ for all } \lambda \ge 0, \text{ unless every } f_p = 0.

In :math:`e^{\sum\lambda}\operatorname{E}[h]`, the coefficient of :math:`\lambda_p` alone comes from a count of one in
cell :math:`p`, which is recorded as 0. So it equals the constant term, :math:`h(0, 0, \dots)`. The constant term must
be 0, and the coefficient of :math:`\lambda_p` must be :math:`f_p`.

**Proof:** ``tests/theory/test_refiner.py::test_no_unbiased_estimator`` (one cell, :math:`c = 1, 2, 3`; two cells,
:math:`c = 1`).

So a region's recorded sum misses the light the cut removes, and the miss can only be bounded. Per cell it is the
light below the cut, :math:`\lambda P(n \le c - 1)` (:eq:`mom-deficit`), and whatever :math:`\lambda`,

.. math::
    :label: rf-cut-bound

    0 \le \lambda P(n \le c - 1) \le \kappa_c, \qquad \kappa_1 = e^{-1}, \quad \kappa_2 = \phi^3 e^{-\phi} = 0.840,

(:math:`\phi` the golden ratio). The bias of a region's feature about a population's mean :math:`m` is therefore at
most :math:`\kappa_c \sum_{p \in R} |f_p - m| / (L P)_p`. That depends only on the region's cells, not on the light.
For a box of 7 × 7 pixels and 3 frames (with :math:`LP` constant over it, and :math:`N` counted in its units),
:math:`\sum |x - m| = 252` cell-pixels along one axis. At :math:`c = 1` a first moment of :math:`N` photons is off by at most :math:`92.7/N` px: 0.0093 px at :math:`10^4`. Its noise is
:math:`\sigma/\sqrt{N}`, so the bound is below the noise once :math:`N \ge (92.7/\sigma)^2`: 8600 photons for a
spot of :math:`\sigma = 1` px.

**Proof:** ``tests/theory/test_refiner.py::test_cut_deficit_bound``

The bound falls as :math:`1/N` and the noise as :math:`1/\sqrt{N}`. Faint spots are therefore the ones whose cut bias
can exceed their noise, by a factor this bound gives. The bound is tight in the worst case: light of one photon per
cell over the whole box. For a soft box every cell is weighted by its window, :math:`\kappa_c\sum_p|\phi_p(f_p -
m)|/(LP)_p`. The group rule
--------------

Every kept neighbour of a kept pixel is in its group, so :math:`|G_p| \ge 1 +` (its kept neighbours) on every
pattern. The probability of a small group then falls in each neighbour's :math:`a_q`. So if every neighbour of
:math:`p` is kept with probability at least :math:`a_*`,

.. math::
    :label: rf-group

    1 - w_p = P(|G_p| < m \mid p \text{ kept}) \le \sum_{j \le m - 2} \binom{8}{j} a_*^j (1 - a_*)^{8 - j}
    \quad (m = 3:\ (1 - a_*)^8 + 8 a_* (1 - a_*)^7),

:math:`8.2 \times 10^{-5}` when each neighbour holds 3 photons (:math:`a_* = P(n > 1)` at :math:`\lambda = 3`). The
group rule's loss is then :math:`e_p(1 - w_p)` per cell (:eq:`mom-deficit`).

**Proof:** ``tests/theory/test_refiner.py::test_group_rule_bound`` (the pattern inequality on every pattern checked,
through :func:`anri.io.imaged11.segment`; the derivative; the number; and the lone pair).

Without a bound on the neighbours' light there is none on the loss: two adjacent bright pixels with dark
neighbours are removed whole at :math:`m = 3`, however bright. (A5) rules such spots out, with one more property of
the point spread: that it is radially non-increasing, as a mixture of centred Gaussians is. Two facts follow.

**Leak inside a cell.** For a photon arriving anywhere in cell :math:`p`, each edge neighbour receives at least

.. math::
    :label: rf-psf-leak

    \ell = \sum_c f_c\left[\Phi(2/s_c) - \Phi(1/s_c)\right]\left[\Phi(1/s_c) - \tfrac{1}{2}\right]

of it (components of share :math:`f_c` and sd :math:`s_c`, in pixels). Each component's mass factorises; the mass
across the edge grows as the photon nears it; the mass along the edge falls as the photon leaves the middle. So the
least is at the far corner. For the measured point spread, :math:`\ell = 0.0124`.

**Reflection outside a cell.** A photon arriving beyond an edge of :math:`p` puts at least as much light in the cell
across that edge as in :math:`p`. Reflecting across the edge's line maps :math:`p` onto that cell and brings every
point of :math:`p` closer to the photon.

**Proof:** ``tests/theory/test_refiner.py::test_psf_leak_number`` (the monotonicities and the number),
``tests/theory/test_refiner.py::test_reflection_lemma``

Together, whatever the light arriving on the detector, the four edge neighbours of a cell hold at least
:math:`\ell\lambda_p`, and those of a pair of cells (six) at least :math:`\min(\ell, \tfrac{1}{2})` of the pair's
light. The largest of :math:`n` cells holds at least their mean, and :math:`P(n \le c)` falls with the light. So a cell
is in a group smaller than 3 with probability

.. math::
    :label: rf-group-psf

    1 - w_p \le 9\, P\big(n \le c \mid \ell\lambda_p/6\big), \qquad
    e_p(1 - w_p) \le 9\lambda_p P\big(n \le c \mid \ell\lambda_p/6\big) \le \frac{54\,\kappa_{c+1}}{\ell},

for any spot. The first term is the cell alone, the other eight the cell with one kept neighbour. The constant is
:math:`3.6 \times 10^3` photons per cell for the measured point spread, reached near :math:`\lambda_p \approx
800`.

**Proof:** ``tests/theory/test_refiner.py::test_group_rule_psf_bound``

The bound is rigorous and weak. It takes every photon at the worst place in its cell (the corner), every neighbour
at its least, and a union over eight pairs. A spot centred on a pixel leaks about three times :math:`\ell` into each
neighbour, and :doc:`recording`'s table shows such spots kept above about 100 photons. Only a model of where in the
cell the light falls would close the gap, and that is a shape. The page's own conclusion stands: in faint compact
spots the group rule's loss is bounded, not known. :eq:`rf-group-psf` puts it in :math:`\bar\Delta` as the
worst case; :eq:`rf-group` is the sharper bound wherever the neighbours' recorded light shows them bright.

Noise and error bars
--------------------

Each recorded value is a non-decreasing function of every cell's count: a kept pixel stays kept with more counts, and
more kept pixels only join groups. The counts are independent, so by Harris' inequality (the one-variable step,
:math:`2\operatorname{Cov}(f, g) = \operatorname{E}[(f(X) - f(Y))(g(X) - g(Y))] \ge 0`, applied one count at a time
by conditioning)

.. math::
    :label: rf-harris

    \operatorname{Cov}(r_p, r_q) \ge 0 \quad \text{for all } p, q,

and :math:`\operatorname{Cov}(r_p, r_q) = 0` beyond the :math:`(4m - 3) \times (4m - 3)` stencil (:doc:`recording`).
A sum with non-negative weights therefore has a variance at least the sum of its cells' variances: treating cells, or
regions closer than :math:`2(m - 1)` pixels in a frame, as independent understates every error bar, never overstates
it.

**Proof:** ``tests/theory/test_refiner.py::test_recorded_values_increasing`` (monotonicity through
:func:`anri.io.imaged11.segment`, every pattern of counts 0-3 on a strip, :math:`m = 1, 2, 3`; the one-variable
identity).

Error bars that need no noise model come from the residuals (:eq:`rf-linear`). Group the regions into blocks
independent of each other: connected components of the graph joining regions of one frame and dty row that are
within :math:`2(m - 1)` pixels, so different frames, rows and far regions are independent exactly, and
:math:`\matr{\Sigma}` is block-diagonal. The estimate's covariance is then :math:`\sum_b
\matr{A}_{:b}\matr{\Sigma}_{bb}\matr{A}_{:b}^T`. The block sandwich :math:`\sum_b
\matr{A}_{:b}\vec{e}_b\vec{e}_b^T\matr{A}_{:b}^T` puts the block of :eq:`rf-linear`'s residual covariance,
:math:`[(\matr{I} - \matr{H})(\matr{\Sigma} + \vec{\Delta}\vec{\Delta}^T)(\matr{I} - \matr{H})^T]_{bb}`, in place
of :math:`\matr{\Sigma}_{bb}`. So it errs large by the bias and small by the leverage :math:`\matr{H}`, whose share
falls as the number of unknowns over the number of blocks. It is consistent as the blocks per unknown grow, with no
model of the noise.

Counting the unknowns
---------------------

Merged light is seen only through ray sums, so a merged domain's unknowns cannot outnumber its independent rows. A
reflection's Friedel mate, :math:`-\vec{h}` at :math:`\omega + \pi`, sees the same rays, since :math:`\text{dty}_v(\omega
+ \pi) = 2y_0 - \text{dty}_v(\omega)`, with :math:`\vec{g} \to -\vec{g}`. Its first-moment rows of :math:`\matr{G}` are
minus this reflection's, and its count and metric rows are equal: it adds photons, not equations. For a domain
:math:`D` voxels across (a disc of :math:`\pi D^2/4` voxels, rows at the beam's FWHM), seen by :math:`M'` reflections
with distinct rays (Friedel pairs once), each reflection gives at most :math:`D` rows per statistic, so

.. math::
    :label: rf-count

    \operatorname{rank}\matr{G} \le \#\text{rows}
    \ \Rightarrow\
    D \le \frac{4M'}{\pi}\ \ (V), \qquad
    D \le \frac{4M'}{3\pi}\ \ (\matr{Y}^{(1)}:\ 3 \text{ per row, } 9 \text{ per voxel}), \qquad
    D \le \frac{2M'}{3\pi}\ \ (\text{the metric}:\ 1 \text{ per row, } 6 \text{ per voxel}),

as necessary conditions, not sufficient ones. For :math:`M = 300` reflections (:math:`M' = 150`) the limits are 191, 64
and 32 voxels. A uniformly oriented grain of 50-100 µm, scanned at 1 µm, exceeds the metric's. Its per-voxel strain is
then not determined by any statistic, before noise, the weak combinations or the beam's transfer enter, and the
singular values say so (:eq:`rf-smin`). Windows (:eq:`rf-window`) add rows only where the populations' light separates
along the ring, as in a deformed grain, not where it coincides.

**Proof:** ``tests/theory/test_refiner.py::test_count`` (the Friedel mate's rays and signs, symbolic; the counts'
arithmetic; the numbers).

**Resolution in a merged domain.** The count says whether a domain's fields are determined voxel by voxel; when they
are not, the Fourier slice says what is. Let a field of :math:`m` components :math:`\vec{e}(\vec{x})` (:math:`m = 1`
for :math:`V`, 3 for a row of the first moments, 6 for the metric) be supported in a disc of radius :math:`R = D/2`
voxels. A reflection with distinct rays sees the scalar :math:`\vec{q}_h^T\vec{e}`, and its rows' transform is that of
:math:`\vec{q}_h^T\hat{\vec{e}}(\vec{k})` on the line through the origin normal to its rays: two points of every circle
:math:`|\vec{k}| = \rho`. On that circle :math:`\hat{\vec{e}}` is a sum of angular harmonics :math:`e^{in\psi}`, each
an integral of :math:`J_n(\rho r)` over :math:`r \le R`, and :math:`|J_n(x)| \le (x/2)^n/n!` makes those with
:math:`|n| > \rho R` negligible. So the circle carries about :math:`m(2\rho R + 1)` unknowns against :math:`2M'`
samples, and

.. math::
    :label: rf-resolution

    \rho_{\max} = \frac{M'/m - 1/2}{R}, \qquad
    \Delta = \frac{\pi}{\rho_{\max}} = \frac{\pi m D}{2M' - m}\ \text{voxels}, \qquad
    \Delta \le 1 \iff D \le \frac{2M' - m}{\pi m}:

below :math:`\rho_{\max}` every frequency is determined where the :math:`\vec{q}_h` of the reflections near each
direction span the :math:`m` components; above it only frequencies near the reflections' own lines are. The
half-period :math:`\Delta`, the smallest feature resolved in every direction, grows linearly with the domain's width.
Full resolution needs half the width :eq:`rf-count` allows, which is necessary only. For Ni with 30 rings
(:math:`M' = 868`) the metric (:math:`m = 6`) is resolved voxel by voxel up to 92 voxels across; in a domain 348
voxels across (z45's largest grain), :math:`\Delta = 3.8` voxels.

**Proof:** ``tests/theory/test_refiner.py::test_resolution`` (the Bessel bound and its fall, at 30 digits; the count of
unknowns and samples on a circle; the numbers).

What an estimate gives there is a projection. With :math:`\matr{G}` rank-deficient there is no left inverse, and any
solution of the normal equations reached from :math:`\vec{Y}_{\text{ref}}` (the start, or a prior) is

.. math::
    :label: rf-null-bias

    \hat{\vec{Y}} = \matr{P}\vec{Y} + (\matr{I} - \matr{P})\vec{Y}_{\text{ref}}, \qquad
    \operatorname{E}[\hat{\vec{Y}}] - \vec{Y} = -(\matr{I} - \matr{P})(\vec{Y} - \vec{Y}_{\text{ref}}), \qquad
    \|\matr{P}(\vec{Y} - \vec{Y}_{\text{ref}})\| \le \|\vec{Y} - \vec{Y}_{\text{ref}}\|,

with :math:`\matr{P}` the projector on the row space (in the solver's metric). A combination whose functional lies in
the row space is unbiased; the domain's mean (:math:`\vec{k} = 0`, seen by every reflection) is one. Finer variation is
pulled towards the reference, in total never enlarged, though single voxels can over- or undershoot and the
components can mix (the projector couples them). So a map of a large merged domain is smoothed to about
:math:`\Delta` and damped towards its start, whatever the solver; the guard is to report each merged domain's
:math:`\Delta`, computed from its own reflections' angles and :math:`\vec{q}_h` (the reflections near each direction must
span the components), beside its map. Separated populations (deformed grains whose light the windows separate) are
not limited this way.

**The guard, per direction.** Locally the same count gives :math:`\Delta(\psi) = R\,\Theta_m(\psi)`, with
:math:`\Theta_m(\psi)` the narrowest arc of Fourier-line directions about :math:`\psi` whose reflections span the
:math:`m` components: an arc of width :math:`\Theta` carries :math:`m\rho R\Theta/\pi` unknowns on the circle of
radius :math:`\rho` against one sample per line in it. For :math:`M'` evenly spread lines :math:`\Theta_m = m\pi/M'`
and :math:`\Delta = \pi m D/(2M')`, :eq:`rf-resolution` without its zero harmonic. Two choices make it a number. Spanning
is measured against how the data set sees each component: the arc's Gram matrix, whitened by that of every line's rows
at its own direction (where its component along the ray is :math:`\pm\sin\theta`), must have its smallest
eigenvalue at least :math:`\tau^2` of its mean (:math:`\tau = 0.1`); so the weak block's :math:`\sin\theta` is the
baseline, and its cost is reported as the gains :math:`s_{\text{rms}}`, :math:`s^2_{\text{rms}}` (:eq:`rf-amplify`),
not as resolution. And :math:`R` is the domain's circumscribed radius, which errs large. On z45 (30 Ni rings, 0.25 µm
voxels, 5° flood-fill grains each with one mean orientation, which errs large too) the metric's half-period is 1.2
voxels in the median direction of the median grain and 6.8 in the largest grain, whose worst direction reaches 17.9
voxels (4.5 µm): the reflections' angles cluster.

**Definition:** the guard's measure of spanning and its :math:`\tau`; the uniform limit is
``tests/theory/test_refiner.py::test_resolution``. **Measured:** the z45 numbers, ``anri/sandbox/refine_soft/resolution.py``.

**Proof:** ``tests/theory/test_refiner.py::test_resolution`` (the Bessel bound and its decay, at 30 digits; the count
of unknowns and samples on a circle and the resolution, symbolic; the projection's bias and norm for a
rank-deficient system, symbolic; a functional in the row space unbiased; the numbers).

The weak directions
-------------------

Two months of refiners (tomography, pixel-wise EM, first moments, second moments, Gaussian populations) have
shared one failure: misfits between model and data are absorbed by the weak combinations of :doc:`limits` and by
free variables such as spreads, which run to unphysical values. This section derives why, for any statistic, and
what estimate avoids it.

**No statistic sees them.** A reflection carries the in-plane spatial frequency :math:`\vec{k}` only if its ray runs
along :math:`\vec{\xi} = \hat{\vec{z}} \times \hat{\vec{k}}` (the Fourier slice, :eq:`lim-slice`). Its
:math:`\vec{g}_0` is then :math:`a\hat{\vec{k}} + c\hat{\vec{z}} + s\hat{\vec{\xi}}`, with :math:`s` of the order
of :math:`\sin\theta` (:eq:`lim-ray`). Each of its photons has :math:`\vec{g} = \matr{F}\vec{g}_0`, so for every
function :math:`f`,

.. math::
    :label: rf-weak-any

    f\big((\matr{F} + \vec{v}\hat{\vec{\xi}}^T)\,\vec{g}_0\big) = f(\matr{F}\vec{g}_0) \quad \text{at } s = 0,
    \qquad
    \vec{g}_0^T\matr{C}\vec{g}_0 = a^2 C_{kk} + c^2 C_{zz} + 2ac\, C_{kz} + 2as\, C_{k\xi} + 2cs\, C_{z\xi} + s^2 C_{\xi\xi}.

So the data at frequency :math:`\vec{k}` see each population's :math:`\matr{F}` acting on :math:`\hat{\vec{k}}`
and :math:`\hat{\vec{z}}`, and its action on :math:`\hat{\vec{\xi}}` only through :math:`s`. To first order
:math:`\matr{F}\hat{\vec{\xi}} - \hat{\vec{\xi}} = -\matr{\beta}^T\hat{\vec{\xi}}`, the row :math:`\hat{\vec{\xi}}` of the
real-space distortion (:eq:`lim-slice`, :eq:`lim-weak-parts`). This holds whatever is
computed from them: pixels, histograms or moments of any order, the cut and the group rule included, since all of
these are functions of the photons' :math:`\vec{g}`. The metric's :math:`C_{\xi\xi}` is seen through :math:`s^2`. The
weak combinations are a property of single-axis scanning, not of a method. The second moments
:math:`\matr{Y}^{(2)}[\vec{g}_0, \vec{g}_0]` carry the same weights, so a population's spread has weak components too:
its spread of :math:`\matr{F}\hat{\vec{\xi}}`.

**Proof:** ``tests/theory/test_refiner.py::test_weak_for_any_statistic``

**How a misfit reaches them.** With :math:`\matr{G} = \matr{U}\matr{S}\matr{V}^T` (whitened by the weights), the
least-squares estimate's bias along the right singular vector :math:`\vec{v}_i` is
:math:`\langle\vec{u}_i, \vec{\Delta}\rangle / s_i` (:eq:`rf-linear`). A weak combination has :math:`s_i \propto
\sin\theta`, or :math:`\sin^2\theta` for :math:`C_{\xi\xi}`, so any misfit with any overlap on its data pattern
:math:`\vec{u}_i` is amplified by :math:`1/s_i`. For Ni (111 at 70 keV, 111 and 420 at 43 keV)
:math:`\sin\theta` = 0.0435, 0.0709 and 0.183: amplification by 5.5-23, and by 30-530 for :math:`C_{\xi\xi}`. A
nuisance fitted alongside (a free spread, a width) can only lower the effective :math:`s_i`, never raise it: its
Schur complement :math:`\vec{g}^T\matr{P}\vec{g} \le \vec{g}^T\vec{g}`. A misfit that a free spread could absorb is
absorbed there, at whatever value of the spread it takes.

.. math::
    :label: rf-amplify

    \vec{b} = \sum_i \frac{\langle\vec{u}_i, \vec{\Delta}\rangle}{s_i}\,\vec{v}_i, \qquad
    s_{\text{weak}} \propto \sin\theta, \qquad
    \vec{g}_w^T\matr{P}_\eta\vec{g}_w \le \vec{g}_w^T\vec{g}_w .

**Proof:** ``tests/theory/test_refiner.py::test_weak_amplification``,
``tests/theory/test_refiner.py::test_sin_theta_numbers``

**On a voxel grid they are seen through the model's geometry.** :eq:`rf-weak-any` is exact for continuous fields.
A reciprocal deformation constant on voxels of step :math:`h`, :math:`\matr{\beta}^*(\vec{x}) = \sum_v \matr{B}_v\chi(\vec{x} -
\vec{x}_v)`, has the transform :math:`\hat\chi(\vec{k})\matr{B}(\vec{k})`, with :math:`\matr{B}(\vec{k}) = \sum_v
\matr{B}_v e^{-i\vec{k}\cdot\vec{x}_v}` periodic on the reciprocal lattice. The reflections that carry an alias
:math:`\vec{k}_n = \vec{k} + 2\pi\vec{n}/h` see :math:`\matr{B}(\vec{k})` applied to :math:`\hat{\vec{k}}_n` and
:math:`\hat{\vec{z}}`, and :math:`\hat{\vec{k}}_n` has a component along :math:`\hat{\vec{\xi}}(\vec{k})`:

.. math::
    :label: rf-discrete

    \matr{B}(\vec{k} + 2\pi\vec{n}/h) = \matr{B}(\vec{k}), \qquad
    \matr{B}\hat{\vec{k}}_n = (\hat{\vec{k}}_n\cdot\hat{\vec{k}})\,\matr{B}\hat{\vec{k}}
    + \sin(\psi_n - \psi)\,\matr{B}\hat{\vec{\xi}},

with :math:`\psi`, :math:`\psi_n` the directions of :math:`\vec{k}` and :math:`\vec{k}_n`. So a voxel model sees its
weak combination :math:`\matr{B}(\vec{k})\hat{\vec{\xi}}(\vec{k})` with the coefficient :math:`\sin(\psi_n -
\psi)\,\hat\chi(\vec{k}_n)\,T(\vec{k}_n)`: through the voxel's assumed shape :math:`\hat\chi` and the beam's
transfer :math:`T` at frequencies beyond the beam's resolution. At the first alias of a beam whose FWHM is the voxel
step, :math:`T = e^{-\pi^2/(4\ln 2)} = 0.028` (:eq:`lim-transfer`, :math:`\Lambda = 1`), before :math:`\hat\chi`'s
factor: of the same order as the combination's physical visibility, :math:`\sin\theta = 0.04`-0.18 times its
coefficient. A voxel model therefore sees its weak combinations about as much through its own discretisation as
through the physics.

**Proof:** ``tests/theory/test_refiner.py::test_discrete_weak_directions`` (the periodicity; the decomposition; the
number).

The real sample is not constant on voxels: its content at :math:`\vec{k}_n` is its own structure at that frequency,
unrelated to :math:`\matr{B}(\vec{k})`. So a voxel model fits its weak combinations from the high-frequency tails of
its beam profile and voxel shape, which are exactly what a wrong beam profile or an unmodelled runout makes wrong.
That is the mechanism of the failures: the weak combinations are set by the model's errors, not by the data.

**Errors in the geometry.** An error :math:`\delta\matr{G}` (beam weights, a runout of about 1 µm, a beam profile
known only roughly) gives a misfit :math:`\delta\matr{G}\,\vec{Y}`, and :math:`\vec{Y}` is dominated by the lattice
itself: :math:`\matr{Y}^{(1)} \approx V\matr{I}`. How much of it reaches the deformation comes in three parts.

The features' form does not matter to a fit that keeps the statistics' covariance. An invertible recombination
:math:`\vec{T}' = \matr{Q}\vec{T}`, such as centring, maps :math:`\matr{G}` to :math:`\matr{Q}\matr{G}` and
:math:`\matr{\Sigma}` to :math:`\matr{Q}\matr{\Sigma}\matr{Q}^T`. Since :math:`\matr{Q}^T(\matr{Q}\matr{\Sigma}
\matr{Q}^T)^{-1}\matr{Q} = \matr{\Sigma}^{-1}`, the generalised-least-squares estimate is unchanged, and so is its
bias. Centring the features on a reference per region, :math:`\vec{g} - \vec{g}_R` and :math:`|\vec{g}|^2 -
|\vec{g}_R|^2` with the counts alongside, matters only for weights that drop the covariance, such as diagonal weights.
The uncentred :math:`T[\vec{g}]` is almost :math:`\vec{g}_R T[1]`; centring removes that correlation, and diagonal
weights then come close to the full ones.

A population's error common to all of its rows is absorbed exactly. Write the weights' error as :math:`\delta a_{bk}
= a_{bk}(\epsilon_k + \nu_{bk})`, with :math:`\epsilon_k` the part common to every row and reflection of population
:math:`k`. Then :math:`(V_k, \matr{Y}_k) \to (1 + \epsilon_k)(V_k, \matr{Y}_k)` reproduces the data, and the mean
deformation :math:`\matr{Y}_k/V_k` does not change. The rest, :math:`\nu_{bk}`, which varies from row to row, cannot
be absorbed by any per-population unknown. It reaches a region's centred first moment as

.. math::
    :label: rf-centre

    \sum_k a_{bk}\,\nu_{bk}\,V_k\,(\vec{m}_k - \vec{g}_R), \qquad \vec{m}_k = \matr{Y}^{(1)}_k\vec{g}_0/V_k,

proportional to each population's deviation from the region's reference. Nothing here assumes grains. A region is
whatever populations overlap in that reflection and row. With :math:`\vec{g}_R` the region's predicted light-weighted
mean, the deviation is the spread of those populations' mean scattering vectors. Where they are nearly co-oriented it
is about :math:`10^{-3}` of the lattice. Where a region merges misoriented populations (a strongly deformed voxel's
populations, or unrelated spots that overlap on the ring) it is their misorientation, up to degrees. So the
protection holds region by region, and is weakest where regions are most merged. The misfit left for the deformation
is the row-to-row part :math:`\nu` of the geometry's relative error, times that spread. A runout that is common to
every voxel and periodic in omega is also of the drift's form (:mod:`anri.index.axis`, measured from Friedel pairs),
and can be fitted as one function of omega for the whole map.

**Proof:** ``tests/theory/test_refiner.py::test_centred_features`` (the recombination identity; the common scale
absorbed; the misfit's form)

**What to estimate.** Every voxel's numbers are estimated by the left inverse of :eq:`rf-linear`, each with its own
covariance and its own bias bound :math:`\sum_j |A_{ij}|\bar\Delta_j`, and reported as not determined where the bound
or the error bar exceeds the precision sought. Nothing is removed from the estimate and no voxel's value depends on a
prior over its neighbours'; the singular directions (:eq:`rf-smin`) are a diagnostic of which combinations are weak,
not a step of the estimate.

**Anri's rule:** no truncation. Keeping only the singular directions with :math:`s_i \ge s_{\min}` would estimate
:math:`P_{\text{seen}}\vec{Y}` (:eq:`rf-project`), not :math:`\vec{Y}`: the right singular vectors span many voxels,
so each voxel's value would become a combination of its neighbours' (the resolution matrix :math:`P_{\text{seen}} =
\sum_{s_i \ge s_{\min}}\vec{v}_i\vec{v}_i^T`), and the directions dropped include those the beam's transfer
attenuates (:eq:`lim-transfer`): a coupling between voxels and a low-pass filter. Its bias bound, below, is stated so
that the cost of what Anri does not do is known.

.. math::
    :label: rf-project

    \hat{\vec{Y}}_{\text{seen}} = \sum_{s_i \ge s_{\min}} \frac{\langle\vec{u}_i, \vec{T}\rangle}{s_i}\,\vec{v}_i,
    \qquad
    |\operatorname{E}[\hat{\vec{Y}}_{\text{seen}}] - P_{\text{seen}}\vec{Y}| \le \frac{|\vec{\Delta}|}{s_{\min}}.

**Proof:** ``tests/theory/test_refiner.py::test_projected_estimator``

No constraint between voxels fills the weak combinations (:doc:`limits`, Anri's rule): a no-dislocation
constraint would fill two of the three and couple neighbouring voxels. Separated populations are not affected: alone
in their regions, they are seen in every reflection with all nine numbers (:doc:`limits`), with no tomography to
weaken them.

Are regions needed?
-------------------

The regions (boxes and their unions) are the refiner's most delicate part: they come from a model, they must hold
all of their populations' light, and a region chosen from the data is biased (:eq:`mom-select`). This section asks
whether a shape-free refiner can do without them, and what their data-dependence actually costs.

**Why regions.** Any statistic summed over a fixed set :math:`R` of cells has the expectation :math:`\sum_k a_{bk}\int
K_R(\matr{F})\,d\mu_k(\matr{F})` (:eq:`rf-hist`, at :math:`\kappa = 0`; :eq:`rf-beam-exact` in general), with :math:`K_R(\matr{F})` the probability that a photon of a
sub-volume :math:`\matr{F}` lands in :math:`R`. The unknowns of a moment refiner are a few moments of each population
(:eq:`rf-moments`), not its whole distribution. :math:`\int K_R\,d\mu` is a function of those moments for every
:math:`\mu` only if :math:`K_R` is constant on the population's support: only if :math:`R` holds all of its light.
Otherwise two distributions with the same mass and mean put different light in :math:`R`. For an edge of the
instrument's kernel (width :math:`w`) at distance :math:`c` from a population's mean, one point at the mean and two
points :math:`\pm e` either side of it differ by

.. math::
    :label: rf-forced

    \Phi\!\left(\frac{c}{w}\right) - \tfrac{1}{2}\left[\Phi\!\left(\frac{c + e}{w}\right) + \Phi\!\left(\frac{c - e}{w}\right)\right]
    \ne 0 \quad (c \ne 0,\ e > 0),

while a region holding every photon of both gives each exactly its mass. So a refiner whose unknowns are moments, with
no model of the sample's spread, needs regions complete for their populations. Fixed bins do not escape this: a bin
defined on the detector cuts a population's light by its shape, and a bin defined in orientation space (a cell of
:math:`\matr{F}`, so that it means the same sub-population in every reflection) has, in each reflection, the image
of the cell widened by the instrument as its complete region: a box.

**Proof:** ``tests/theory/test_refiner.py::test_regions_forced`` (the difference at the page's example; a complete
region's sum is the mass for any distribution).

**The alternative, and its cost.** Without complete regions, the unknowns must be the distributions themselves,
resolved finely enough that :math:`K_R` is linear across each cell of :math:`\matr{F}`: each voxel's mass and first
moment per cell, with the instrument's kernel known. For a cell of half-width :math:`\delta` and a kernel of width
:math:`w`, the mass of a pixel or frame :math:`K(\mu) = \Phi((b - \mu)/w) - \Phi((a - \mu)/w)` has
:math:`|K''| \le 2\varphi(1)/w^2` (since :math:`|z\varphi(z)| \le \varphi(1)`), so linearising it across the cell errs
by

.. math::
    :label: rf-cell-linear

    |K(\mu + \delta) - K(\mu) - K'(\mu)\,\delta| \le \varphi(1)\left(\frac{\delta}{w}\right)^2 = 0.242\left(\frac{\delta}{w}\right)^2,
    \qquad
    n_{\text{cells}} = \left(\frac{\Delta}{2\delta}\right)^3,

of the cell's light, in every cell of the data it reaches; :math:`n_{\text{cells}}` cells cover a population of
rotation range :math:`\Delta`. At ID11's instrument width (:math:`w \approx 0.01°`), :math:`\delta = w/10` keeps the
error at :math:`2.4 \times 10^{-3}`, and needs :math:`1.25 \times 10^5` cells for a population spread over 0.1° and
:math:`1.25 \times 10^8` over 1°, each with ten unknowns, in every voxel. The moments need sixteen. For a deformed
sample the regions are therefore not a convenience: without them, the problem is the indexer's tomography
(:doc:`indexing`) at a thousand times its orientation resolution. For a nearly perfect crystal, whose spread is the
instrument's, the cells are few and the alternative is affordable.

**Proof:** ``tests/theory/test_refiner.py::test_cell_linearisation`` (the bound on :math:`|z\varphi(z)|`; Taylor's
remainder; the numbers).

**What a data-chosen region costs.** The regions come from the indexer, fitted to the same data, so they are random.
That alone does not bias the statistic beyond a measurable amount. If the chosen region :math:`\hat{R}` lies between
two fixed regions, :math:`R_0 \subseteq \hat{R} \subseteq R_1`, then for any features :math:`f_p`,

.. math::
    :label: rf-sandwich

    \Big|\sum_{p \in \hat{R}} r_p f_p - \sum_{p \in R_0} r_p f_p\Big| \le \sum_{p \in R_1 \setminus R_0} r_p |f_p|,
    \qquad
    \Big|\operatorname{E}\Big[\sum_{p \in \hat{R}} r_p f_p\Big] - \sum_{p \in R_0}\operatorname{E}[r_p] f_p\Big|
    \le \sum_{p \in R_1 \setminus R_0}\operatorname{E}[r_p]\,|f_p| :

the sum over :math:`R_0` is a fixed region's, unbiased (:eq:`mom-expect`), and everything the choice can change lies
in the band :math:`R_1 \setminus R_0`, whose light is the expectation of a fixed region's sum and so is measured
without bias by the data there. With the indexer's orientation within :math:`e` of the truth (:eq:`rf-box-margin`),
:math:`R_0` and :math:`R_1` are the boxes for the extreme placements within :math:`e`, both fixed by the truth: the
band is a shell of width about :math:`2e` in the box margins, far from the spots' centres, and its light is the
selection bias's bound. Where the indexer's error exceeds :math:`e` (a probability its confidence gives), the bound
does not hold, and the report says so. Splitting the data (boxes from some frames, statistics from the others) is not
needed: it would halve the counts to remove a bias the band already bounds.

**Proof:** ``tests/theory/test_refiner.py::test_sandwich`` (every region between :math:`R_0` and :math:`R_1` on a
strip, exactly; the triangle inequality).

.. _theory_refiner_windows:

Windows instead of regions
--------------------------

**When regions merge.** A region is a connected union of boxes, so it grows wherever boxes overlap, and overlap is
what deformed metals do: many populations along each ray, with small accumulating misorientations, lay their boxes
side by side along each ring (the bananas). Take a ring of multiplicity :math:`m_h` (Friedel mates included) and
:math:`N` populations of unrelated orientation lit in a row. Each population's reflections on the ring cross the Ewald
sphere twice per turn. With boxes :math:`b_\eta \times b_\omega` placed independently and uniformly on the ring's
:math:`(\eta, \omega)` torus:

.. math::
    :label: rf-coverage

    \lambda = \frac{2 m_h N\, b_\eta b_\omega}{4\pi^2}, \qquad
    P(\text{a point in no box}) = \Big(1 - \frac{\lambda}{2 m_h N}\Big)^{2 m_h N} \le e^{-\lambda}, \qquad
    \operatorname{E}[\text{other boxes meeting a box}] = 4\lambda\,\frac{2 m_h N - 1}{2 m_h N},

the last for boxes of one size, which meet when their centres are within :math:`2b_\eta \times 2b_\omega`. For Ni 220
(:math:`m_h = 12`) and :math:`N = 3000`, one population per voxel along a ray of a 3000-step map, boxes of 1° give
:math:`\lambda = 0.56`: each box meets 2.2 others, so the regions join along the ring. Boxes of 5° give
:math:`\lambda = 13.9`, and only :math:`9.3 \times 10^{-7}` of the ring is in no box. Boxes of 0.2° meet 0.089 others,
and a 400-step map at 1° meets 0.30. Populations of one grain overlap by design and are merged on purpose; :math:`N`
counts unrelated orientations, which in a texture is every voxel along the ray. The real region sizes are known from
the indexer's boxes before the fit. A region that holds most of a ring gives a handful of moments for thousands of
populations.

**Proof:** ``tests/theory/test_refiner.py::test_coverage`` (:math:`\log(1 - x) \le -x`; the meeting count; the
numbers).

**Soft boxes.** The completeness that :eq:`rf-forced` demands comes from a region's edge: an indicator, whose sum
over a population depends on how its light lies about the edge. A weight that is smooth where every population's
light lies needs no completeness at all. Each population :math:`k` gets, in each reflection, a window
:math:`\phi_k`: a Gaussian of peak 1 and width :math:`W_k` in the angles of :math:`\vec{g}` along and across the
ring and in omega, centred on its predicted spot, and faded to zero before every unmeasured cell (below). It is fixed
before the data, from the indexer's populations and the detector's mask. Its statistic is :eq:`rf-statistic` with each
cell weighted by :math:`\phi_{k,p} = \phi_k(\hat{\vec{g}}_p)`:

.. math::

    T_k[f] = \sum_p \frac{M_{\text{ref}}}{M_j}\,\frac{r_p\,\phi_{k,p}\, f(\hat{\vec{g}}_p)}{L(\hat{\vec{g}}_p) P(\hat{\vec{g}}_p)},
    \qquad f \in \{1,\ \vec{g} - \vec{c}_k,\ |\vec{g}|^2 - |\vec{c}_k|^2\},

(the basis :math:`\{1,\ \vec{g} - \vec{c}_k,\ |\vec{g} - \vec{c}_k|^2\}` spans the same statistics, :eq:`rf-features`;
the code keeps the basis written above, in float64, :eq:`rf-round`).

The soft boxes of other populations overlap it freely. Every population whose light reaches it is in its model: a
photon of population :math:`k'` with scattering vector :math:`\vec{g}` has the weight :math:`\chi(\vec{g}) =
\phi_k(\vec{g})\, w_{bk'}(\omega_h(\vec{g}))`, the window times the beam's weight at the omega where :math:`\vec{g}`
diffracts (A3). The cut, the group rule, the binning and the instrument enter as for regions (below and above). For
any distribution :math:`\mu_{k'}` and any feature :math:`f`, Taylor's theorem for :math:`\chi` about that population's
prediction :math:`\vec{c} = \vec{g}_0` gives

.. math::
    :label: rf-window

    \begin{aligned}
    \int\chi f\, d\mu_{k'} &= \chi(\vec{c})\int f\, d\mu_{k'} + f(\vec{c})\,\nabla\chi(\vec{c})\cdot\vec{m}_1 + R, \qquad
    \vec{m}_1 = (\matr{Y}^{(1)}_{k'} - V_{k'}\matr{I})\,\vec{g}_0, \\
    |R| &\le \tfrac{1}{2}\|\nabla^2\chi\|\int|\vec{g} - \vec{c}|^2\,|f|\, d\mu_{k'}
    + |\nabla\chi(\vec{c})|\int|\vec{g} - \vec{c}|\,|f - f(\vec{c})|\, d\mu_{k'},
    \end{aligned}

with :math:`\|\nabla^2\chi\|` the largest second directional derivative between :math:`\vec{c}` and the light.
:math:`\int f\,d\mu` is linear for each feature: :math:`V`, :math:`\matr{Y}^{(1)}\vec{g}_0 - V\vec{c}_k` and
:math:`\vec{g}_0^T\matr{Y}^C\vec{g}_0 - V|\vec{c}_k|^2` (:eq:`rf-moments`). The metric stays exact under any
rotation (:eq:`rf-invariant`): only the weight is expanded, never the feature.

**Proof:** ``tests/theory/test_refiner.py::test_window_taylor`` (the identity, exact for every affine weight and any
three sub-volumes with any feature values; the moments' linearity; the first-order integral remainder and its
constant).

So each soft box's statistics are linear in :math:`(V, \matr{Y}^{(1)}, \matr{Y}^C)` of every population whose light
reaches it, with coefficients :math:`\chi(\vec{c}_{k'})` and :math:`\nabla\chi(\vec{c}_{k'})` from the geometry,
however the populations overlap. No population needs to be complete in any soft box, and nothing is merged. Two
populations of one voxel are told apart by the difference of their weights in each other's soft boxes, and
:eq:`rf-identify` says what is determined, from those weights. A hard box is the case of an indicator weight. Its
derivatives vanish inside, so a complete box has no remainder, and an incomplete one has no bound (:eq:`rf-forced`).

**What sets the remainder.** :math:`\chi` is the window times the beam's weight, each smooth on its own angular scale:
the window's :math:`W`, and the angle :math:`\sigma_b|\sin\eta|/(r + |r_f|)` of :math:`\vec{g}` over which the voxel
crosses the beam (:eq:`rf-beam-taylor`; a turn of :math:`\vec{g}` moves its omega by the turn over
:math:`|\sin\eta|`). With :math:`a` a population's rms extent about its prediction, which holds the indexer's error
:math:`e` and its spread :math:`s` (:math:`a^2 = e^2 + s^2` for an offset and a spread), the remainder relative to the
population's light is of order :math:`\kappa_w^2`, for

.. math::
    :label: rf-window-norms

    \kappa_w = \frac{a}{W_{\text{eff}}}, \quad
    W_{\text{eff}} = \min\Big(W,\ \frac{\sigma_b|\sin\eta|}{r + |r_f|}\Big); \qquad
    \|\phi'\| = \frac{e^{-1/2}}{\sigma}, \quad \|\phi''\| = \frac{1}{\sigma^2}

for a Gaussian window or beam profile of peak 1 and sd :math:`\sigma`. :math:`\kappa_w` is :eq:`rf-beam-taylor`'s
:math:`\kappa` with the indexer's error added, and the window's own width.

**Proof:** ``tests/theory/test_refiner.py::test_window_norms`` (the critical points of the Gaussian's derivatives and
their values).

**The widths.** For the counts (:math:`f = 1`) the remainder is at most :math:`\tfrac{1}{2}\|\nabla^2\chi\|\,N a^2`
for a population of :math:`N` photons in the row and reflection. Holding it below their counting noise
:math:`\sqrt{N}` (:math:`\rho = 1`, as for the cut in :eq:`rf-bias-neff`), with :math:`\|\nabla^2\chi\| = C/W^2`:

.. math::
    :label: rf-window-width

    W \ge a\,\Big(\frac{C\sqrt{N}}{2}\Big)^{1/2}, \qquad
    C = 1 \ \text{(a Gaussian)}, \qquad C = 13.5 \ \text{(within } W \text{ of an unmeasured cell)}:

7.07 and 22.4 times :math:`a` at :math:`N = 10^4` and :math:`10^6` photons, and 26.0 and 82.2 within the fade
(:eq:`rf-fade`), a widening of :math:`\sqrt{13.5} = 3.68`. A soft box takes the largest width that any population whose light reaches
it asks for. :math:`a` and :math:`N` are the indexer's, so the widths are fixed before the fit. The beam's scale in
:eq:`rf-window-norms` must pass the same test, for the population's spread alone once the beam is taken at its own mean
(:eq:`rf-mean-omega`): :math:`s \le W_{\text{beam}}\,(2/\sqrt{N})^{1/2}`. At 1.5 mm from the axis, a 1 µm beam and
:math:`|\sin\eta| = 0.5`, :math:`W_{\text{beam}} = 1.4 \times 10^{-4}` rad, so a population of :math:`10^4` photons there
would need :math:`s \le 2.0 \times 10^{-5}` rad, against :math:`1.7 \times 10^{-4}` for an instrument-limited one
(0.01°). No width achieves that, since the window cannot make the beam smoother. Such a population is reported as
beyond the beam's limit, with its :math:`\kappa_w`. The first moments' and the metric's remainders are bounded by the same terms of :eq:`rf-window` and
are tested by the doubled widths (:eq:`rf-width-check`).

**Proof:** ``tests/theory/test_refiner.py::test_window_width`` (the inequality solved for :math:`W`; the numbers),
``tests/theory/test_refiner.py::test_window_beam_numbers`` (the beam's scale and the extent it allows).

**Anisotropic windows.** A spot's light is not equally extended in every direction of :math:`\vec{g}`. The detector's
point spread and pixels move :math:`\hat{\vec{k}}_{\text{out}}` across the detector, so they spread :math:`\vec{g}`
radially by :math:`\sigma_{2\theta}/(2\tan\theta)` and along the ring by :math:`\sigma_{2\theta}/(2\sin\theta)` of
:math:`|\vec{g}|`, about equal at low angles and large there: 0.26° on Ni 111 at 0.18972 Å and 139 mm, for a point
spread of 0.7 pixel and the pixel itself. Along :math:`\hat{\vec{k}}_{\text{out}}`, close to the direction a turn in
omega moves :math:`\vec{g}` at low angles, they spread it not at all, and the light there is as narrow as the
indexer's error and the frame allow (0.05°). An isotropic window must then be as wide as the largest extent in
every direction. Take instead a Gaussian of covariance :math:`\matr{\Sigma}_W`, :math:`\phi = \exp(-\tfrac{1}{2}
\vec{y}^T\vec{y})` with :math:`\vec{y} = \matr{\Sigma}_W^{-1/2}(\vec{g} - \vec{c})`. In :math:`\vec{y}` its Hessian
has norm at most 1, so :math:`(\vec{g} - \vec{c})^T\nabla^2\phi\,(\vec{g} - \vec{c}) \le C|\vec{y}|^2`, and the counts'
remainder of :eq:`rf-window` is at most :math:`\tfrac{1}{2}C N \operatorname{tr}(\matr{\Sigma}_W^{-1}\matr{S})`, with
:math:`\matr{S} = \operatorname{E}[(\vec{g} - \vec{c})(\vec{g} - \vec{c})^T]` the light's second moment about the
prediction. Held below the counting noise as in :eq:`rf-window-width`,

.. math::
    :label: rf-window-aniso

    \operatorname{tr}(\matr{\Sigma}_W^{-1}\matr{S}) \le \frac{2}{C\sqrt{N}}, \qquad
    \matr{\Sigma}_W = \frac{3C\sqrt{N}}{2}\,\matr{S}
    \ \text{is the smallest such window}, \qquad
    \frac{\det\matr{\Sigma}_W}{\det(W^2\matr{I})} = \frac{27\det\matr{S}}{(\operatorname{tr}\matr{S})^3} \le 1,

the last against the isotropic window of :eq:`rf-window-width` (:math:`a^2 = \operatorname{tr}\matr{S}`, which is the
case :math:`\matr{\Sigma}_W = W^2\matr{I}` of the first inequality). Smallest means of least volume
(:math:`\det\matr{\Sigma}_W`): it maximises :math:`\log\det\matr{\Sigma}_W^{-1}` under the constraint, and each
principal axis is :math:`\sqrt{3}` times the isotropic factor times its own extent. For the example above (0.26° in
the detector's two directions, 0.05° in the third) the window is 1.21 times the isotropic width in the first two and
0.23 times it in the third, and holds 0.12 of its volume: 8.5 times fewer cells and less of other populations' light. :math:`\matr{S}` needs only an upper bound
in the Loewner order, since :math:`\operatorname{tr}(\matr{\Sigma}_W^{-1}\matr{S})` grows with :math:`\matr{S}`: the
indexer's error contributes :math:`(\vec{\delta}\times\vec{c})(\vec{\delta}\times\vec{c})^T \preceq e^2|\vec{c}|^2
\matr{P}_t` (:math:`\matr{P}_t` the projector on the tangent plane), and the spread and the instrument's independent
offsets (point spread and pixel, sensor depth, the frame's omega width, bandwidth, convergence) add their covariances,
each pushed through its Jacobian to :math:`\vec{g}`. A wider window in the Loewner order keeps the condition, so a
component (:eq:`rf-blocks`) may share one :math:`\matr{\Sigma}_W` that dominates its members'. The fade
(:eq:`rf-fade`) is defined in :math:`\vec{y}`, over unit width, where its constants hold unchanged. Since
:math:`|\vec{y}| \ge |\vec{g} - \vec{c}|/W_{\max}`, with :math:`W_{\max}` the largest principal width,
:eq:`rf-truncate` and :eq:`rf-blocks` hold with :math:`W = W_{\max}`; the gradient's bound becomes
:math:`(R/W_{\min})e^{-R^2/2}`. Joins measured in the windows' own metric would be tighter; they are not derived here.

**Proof:** ``tests/theory/test_refiner.py::test_window_aniso`` (the whitened Hessian's norm; the chain rule for the
quadratic form; Lagrange's stationarity and the constraint for the least volume; the volume ratio by AM-GM; the
Loewner bound for the rotation error; the numbers).

**The beam at each population's own mean.** In :math:`\nabla\chi(\vec{c})` the beam's factor contributes
:math:`w'\,\nabla(\text{dty}\circ\omega_h)`: the light moves between rows by its first moment. So the indexer's error in
a population's mean omega enters :math:`\matr{G}` linearly, through :math:`\vec{m}_1`, with a known coefficient. Its
remainder, though, still holds that error: :math:`a^2 = e^2 + s^2`, and far from the axis :math:`e` alone fails the
beam's test. Under (A7) the weight is known in closed form at any omega, so it need not be expanded about the indexer's
prediction at all. Taken instead about the population's own mean scattering vector, from its first moment,

.. math::
    :label: rf-mean-omega

    \bar{\vec{g}}_k = \frac{\matr{Y}^{(1)}_k\vec{g}_0}{V_k}
    \ \Rightarrow\ \int(\vec{g} - \bar{\vec{g}}_k)\, d\mu_k = \vec{0}, \qquad
    \int\chi f\, d\mu_k = \chi(\bar{\vec{g}}_k)\int f\, d\mu_k + R, \qquad
    P' = -\frac{u}{\sigma_b^2}P, \quad P'' = \frac{u^2 - \sigma_b^2}{\sigma_b^4}P,

the first-order term of :eq:`rf-window` vanishes identically. :math:`R` is :eq:`rf-window`'s remainder with
:math:`\vec{c}` replaced by :math:`\bar{\vec{g}}_k`, and the extent :math:`a` is the spread :math:`s` alone. The
indexer's error is gone from the model and from its remainder. The means come from the fit, so the solve is
iterated: solve with the weights at the current means, take each population's new mean from its fitted first moment,
and repeat. Each step is the linear solve of :eq:`rf-window` expanded about the current means, whose first-order term
is the weights' derivative: Gauss-Newton on the exact Gaussian weight. The soft boxes stay where the indexer put
them; only :math:`\matr{G}`'s weights move. Its convergence is local and is not proved here: each run reports the
means' last step against their error bars, and the first step starts within the indexer's :math:`\kappa_w`. Windows
do not relax :math:`\kappa`, which the spread alone now sets.

**Proof:** ``tests/theory/test_refiner.py::test_mean_omega`` (the first moment about the mean vanishes for any three
sub-volumes; an affine weight about the mean leaves only the covariance term; the Gaussian's derivatives). The beam crossing a population's own omega extent
is a sampling limit (:eq:`rf-beam-voxel`). Soft boxes remove the merging, which comes from the overlap of many
populations, each compact.

**The cut, the choice and the error bars.** The cut's bound for a soft box weights every cell by :math:`|\phi_p|`
(:eq:`rf-cut-bound`). The weights come from the indexer, fitted to the same data. As for regions (:eq:`rf-sandwich`),
the choice can change a statistic by at most the recorded light times the weights' change over the indexer's
uncertainty. The soft boxes overlap, but cells in different frames and rows are independent exactly, so the
sandwich's blocks (:eq:`rf-harris`) are (row, frame) pairs, whatever the soft boxes.

**The check.** Every estimate targets the same moments, whatever the widths. So the solve with every width doubled,
:math:`\hat{\vec{Y}}' = \matr{A}'\vec{T}'`, estimates what :math:`\hat{\vec{Y}} = \matr{A}\vec{T}` does, and the two
differ only by their remainders and their noise:

.. math::
    :label: rf-width-check

    \operatorname{E}\big[\hat{\vec{Y}} - \hat{\vec{Y}}'\big] = \matr{A}\vec{\Delta} - \matr{A}'\vec{\Delta}', \qquad
    \operatorname{Cov}\big[\hat{\vec{Y}} - \hat{\vec{Y}}'\big] = \sum_b (\matr{A}_{:b}\vec{\xi}_b - \matr{A}'_{:b}\vec{\xi}'_b)
    (\matr{A}_{:b}\vec{\xi}_b - \matr{A}'_{:b}\vec{\xi}'_b)^T \text{ in expectation},

with :math:`b` the (row, frame) blocks, :math:`\vec{\xi}` the noise, and the block sandwich estimating the covariance
from the residuals. A difference beyond :math:`z` of its standard deviations shows a remainder that the bound did not
hold, and the population is reported as not determined. The check is necessary, not sufficient. Where the beam's
scale sets :math:`W_{\text{eff}}`, doubling :math:`W` leaves the remainder alone and the check cannot see it, so
:math:`\kappa_w` is reported beside it.

**Proof:** ``tests/theory/test_refiner.py::test_width_check`` (two left inverses of two systems with the same
unknowns: the expectation of the difference, and its covariance from shared and separate noise, symbolic).

Re-evaluating the joint step
----------------------------

The private iteration tests :eq:`rf-mean-omega` on fixed windows. It uses the same sixteen unknowns,
in coordinates centred on each population's own mean. For :math:`V>0` put

.. math::
    :label: rf-central-moments

    \matr{M}=\matr{Y}^{(1)}/V,\qquad
    \matr{D}=\matr{Y}^{C}/V-\matr{M}^T\matr{M}
      = V^{-1}\int(\matr{F}-\matr{M})^T(\matr{F}-\matr{M})\,d\mu,\qquad
    \vec{g}=\matr{M}\vec{g}_0,\quad d=\vec{g}_0^T\matr{D}\vec{g}_0.

Thus :math:`q=V(|\vec{g}|^2+d)`. The six components of :math:`\matr{D}` remain free in the fit.
Imposing :math:`\matr{D}=0` would equate the metric of a mean with the mean metric even when orientations
vary. No positivity projection is made on the noisy estimate of :math:`\matr{D}`. The change from
:math:`(V,\matr{M},\matr{D})` to the three extensive moments has block triangular derivative with determinant
:math:`V^{15}`. At zero light these intensive quantities have no meaning.

**Proof:** ``tests/theory/test_refine_iteration.py::test_central_moments`` (expand about the weighted mean,
then differentiate the inverse change of coordinates).

For window :math:`i`, let :math:`n=|\vec{c}_i|`, :math:`\vec{l}` be the reading including :eq:`rf-bin-cov`'s
mean displacement and :math:`\matr{S}` the covariance there. Write :math:`\vec{f}_i(\vec{l})` for the five
scaled features in :eq:`rf-round`, :math:`\vec{e}_5` for the last unit vector and :math:`\vec{\Delta}_i`
for :eq:`rf-kernel` with the same scaling. Substituting :math:`\vec{m}=\vec{0}` in :eq:`rf-read-response`
gives each pair's contribution and its differential

.. math::
    :label: rf-central-response

    \begin{aligned}
    \vec{p}_{ij} &= |F_h|^2\,V w\left[
       \phi_i(\vec{l})\left(\vec{f}_i(\vec{l})+\frac{d}{n^2}\vec{e}_5\right)
       +\vec{\Delta}_i(\vec{l},\matr{S})\right],\\
    \delta\vec{p}_{ij} &=
       \frac{\partial\vec{p}_{ij}}{\partial(V,\vec{g},d)}
       \begin{pmatrix}\delta V\\ \delta\matr{M}\vec{g}_0\\ \vec{g}_0^T\delta\matr{D}\vec{g}_0\end{pmatrix}.
    \end{aligned}

The derivative in :math:`\vec{g}` includes the change in the beam weight, landing pixel, parallax, frame
offset and instrument covariance. Compute these at each source once. The pair derivative only needs their
values and first derivatives there. It differentiates the retained approximation, with the same physical
remainders as :eq:`rf-window` and :eq:`rf-kernel`. No term depends on the previous estimate of another voxel.

**Proof:** ``tests/theory/test_refine_iteration.py::test_central_response`` (differentiate a weighted
expectation of the three features and contract the six independent metric entries).

**Instrument integral at the current mean.** Use the actual acquisition row's :math:`dty` in
:eq:`rf-parallax-exact`. The pencil-beam crossing used to place the fixed window need not be the
scattering origin for this row. A transverse error :math:`\Delta x` shifts the apparent angle by
order :math:`\Delta x/D_{\rm det}`, hence the relative vector by order
:math:`\Delta x/(2D_{\rm det}\sin\theta)`. Opposite shifts in adjacent rows can cancel for a single
isolated voxel and still bias a difference of two voxels. Both the centroid and its derivatives in the
wavelength and beam angles use the same origin as :func:`anri.fwd.peak.get_centroid`.

In the nonlinear step replace the Taylor approximation to the instrument integrals in :eq:`rf-central-response`
by :eq:`rf-kernel-exact`. Set :math:`\matr{P}=\matr{\Sigma}_W^{-1}`,
:math:`\vec{b}=\vec{l}-\vec{c}`, :math:`\matr{B}=(\matr{I}+\matr{S}\matr{P})^{-1}` and
:math:`\vec{y}=\matr{B}\vec{b}`. The instrument integral for the five scaled features becomes

.. math::
    :label: rf-central-gaussian

    \vec{p}_{ij} = |F_h|^2\,Vw
       \sqrt{\det\matr{B}}\,e^{-\vec{b}^T\matr{P}\vec{y}/2}
       \begin{pmatrix}1\\ \vec{y}/n\\
       \left[\vec{y}^T(2\vec{c}+\vec{y})+\operatorname{tr}(\matr{B}\matr{S})+d\right]/n^2
       \end{pmatrix}.

Indeed multiplying the completed square's precision by :math:`\matr{S}` on the left gives
:math:`\matr{I}+\matr{S}\matr{P}`. The tilted mean relative to the window solves this system with
right hand side :math:`\vec{b}`, the tilted covariance with right hand side :math:`\matr{S}`.
Continuity extends this expression to singular instrument covariances. The form of the last row
avoids subtracting large nearly equal squared lengths. Differentiate the *whole* expression including
the determinant and pull in :eq:`rf-central-response`'s second line. The Gaussian here matches the
instrument moments, with the non-Gaussian remainder in :eq:`rf-render-equiv`. It places no shape on
the sample. Its :math:`d` enters with the same window mass as the other moments, still subject to the
sample remainder in :eq:`rf-window`.

**Proof:** ``tests/theory/test_refiner.py::test_kernel_exact`` (Gaussian integral),
``tests/theory/test_refine_iteration.py::test_central_gaussian`` (normal equations and shifted metric),
``tests/theory/test_refine_iteration.py::test_central_response_code`` (independent completion of the
square and all sixteen columns), ``tests/theory/test_diffraction.py::test_centroid_code`` (ray trace).

**Code:** :func:`anri.refine._iterate._pair`.

**Reading a binned instrument kernel.** For the analytic check use the same single Gaussian
centroid and covariance as :func:`anri.fwd.render._peak_shape`, in slow pixel, fast pixel and
omega. This check is for a uniform pixel grid, one Gaussian point spread, stationary rows,
unit transmission and complete cells away from the scan and detector edges. It uses no width
of the sample in the instrument kernel. The fixed windows can still use the indexed spread to
choose their extent. Keep the beam at the actual crossing, with the error of :eq:`rf-beam-taylor`.
This is a test of the analytic approximation, not the renderer integral of :eq:`rf-render-equiv`.

Let :math:`\vec{X}` have mean :math:`\vec{m}` and covariance :math:`\matr{C}` before rounding to
the grid. Put :math:`u_i=X_i-X_{c,i}`, :math:`a_i=\operatorname{E}u_i`,
:math:`\kappa_i=\partial_{m_i}a_i`, :math:`v_i=\operatorname{Var}u_i` and
:math:`r_i=u_i-a_i-\kappa_i(X_i-m_i)`. By the Gaussian conditional mean and the derivative of the
Gaussian density, :math:`\operatorname{Cov}(u_i,X_j)=\kappa_i C_{ij}`. Thus :math:`r_i` is
orthogonal to every linear coordinate. With :math:`\matr{T}=\operatorname{diag}(1-\kappa_i)`,

.. math::
    :label: rf-rounded-coordinates

    \operatorname{E}\vec{X}_c=\vec{m}-\vec{a},\qquad
    \operatorname{Cov}(\vec{X}_c) = \matr{T}\matr{C}\matr{T}
         +\operatorname{diag}(v_i-\kappa_i^2 C_{ii})+\matr{R},\qquad
    R_{ii}=0,\quad |R_{ij}|=|\operatorname{E}r_i r_j|\le b_i b_j\quad(i\ne j).

The analytic calculation omits :math:`\matr{R}`. One bound is :math:`b_i=\sqrt{v_i-\kappa_i^2 C_{ii}}`.
A sharper one for the detector uses its independent Gaussian blur of variance :math:`s_i^2`. Condition on
the light before independent blurs. The conditional mean of :math:`r_i` is the conditional mean of
:math:`u_i` with its constant and linear projections removed. Its rms cannot increase on removing
these projections. By :eq:`rf-omega-saw` the unprojected mean is at most
:math:`(h_i/\pi)e^{-\alpha_i}/(1-e^{-3\alpha_i})` in absolute value with
:math:`\alpha_i=2\pi^2s_i^2/h_i^2`, since successive coefficients have ratio at most
:math:`e^{-3\alpha_i}`. Conditional independence and Cauchy-Schwarz therefore allow the smaller of
the two bounds as :math:`b_i` when :math:`s_i>0`. Use :eq:`rf-frame-tail` separately on each axis.
These statements apply to the measured phase. During initialisation :eq:`rf-phase-start` uses the
phase average on the frame axis only.

**Proof:** ``tests/theory/test_refine_iteration.py::test_rounded_coordinates`` (projection,
cross terms, Cauchy-Schwarz and blur bound), ``tests/theory/test_refine_iteration.py::test_rounded_coordinates_code``
(correlated coordinates with different pitches).

**Code:** :func:`anri.refine._iterate._rounded`.

Let :math:`\vec{g}(\vec{x})` and :math:`v(\vec{x})=1/(LP)(\vec{x})` be the reading and the
per-cell factor from :eq:`rf-statistic`. Evaluate them at the rounded mean. Write :math:`\matr{C}_c`
for the covariance used in :eq:`rf-rounded-coordinates`, :math:`\matr{J}` for the reading's derivative
and :math:`H_f:\matr{C}_c=\sum_{ij}\partial_{ij} f\,C_{c,ij}` componentwise. Through second order the
mass multiplier, normalised mean and covariance are

.. math::
    :label: rf-read-curvature

    q=\ell_0\left(v+\tfrac12 H_v:\matr{C}_c\right),\qquad
    \vec{l}=\vec{g}+\tfrac12 H_{\vec{g}}:\matr{C}_c
        +\matr{J}\matr{C}_c\nabla v/v,\qquad
    \matr{S}=\matr{J}\matr{C}_c\matr{J}^T.

Here :math:`\ell_0` is the forward model's Lorentz and polarisation factor at the true central
ray. Multiply :math:`w` by :math:`q` in :eq:`rf-central-gaussian`. Expand the three unnormalised
expectations of :math:`v`, :math:`v\vec{g}` and :math:`v\vec{g}\vec{g}^T` before taking the ratios.
The Hessian term accounts for the curvature of the detector reading and of the rotation.
The last term in the mean is :eq:`rf-kernel-lp` in detector coordinates. For each unnormalised
integrand :math:`f`, the omitted covariance term is bounded by
:math:`\sum_{i<j}|\partial_{ij}f|b_i b_j`, and Taylor's remainder by
:math:`\operatorname{E}[\sup_{0\le t\le1}|D^3 f(\operatorname{E}\vec{X}_c+t\vec{z})[\vec{z},\vec{z},\vec{z}]|]/6`
with :math:`\vec{z}=\vec{X}_c-\operatorname{E}\vec{X}_c`. This bound requires a smooth branch
along those segments. There is no such guarantee at a Lorentz singularity. For angular error
of order :math:`s` a relative shift of order :math:`s^2/\sin^2(2\theta)` can remain even
with a centred source, by the radial derivative in :eq:`rf-kernel-lp`.

**Proof:** ``tests/theory/test_refine_iteration.py::test_read_curvature`` (expand the weighted
expectations, including the normalisation), ``tests/theory/test_refine_iteration.py::test_read_curvature_code``
(independently expanded mixed derivatives and correlations).

**Code:** :func:`anri.refine._iterate._weighted_reading`.

**Working weights for the small experiment.** Let :math:`\matr{C}_i` be the plug-in covariance
from each window's own cells, including the squared monitor and Lorentz corrections. Hold it fixed
during the solve. For a finite weight even on empty windows, set :math:`c_0` to the median
:math:`C_{i,00}/T_{i,0}` over positive counts. If no count is positive take unit scale only to
define a weight. Put :math:`t_i=\sqrt{\lambda_{\max}(\matr{\Sigma}_{W,i})}/|\vec{c}_i|` and use

.. math::
    :label: rf-working-weight

    \matr{K}_i=\matr{C}_i+c_0^2\operatorname{diag}(1,t_i,t_i,t_i,2t_i^2)^2,\quad
    \matr{L}_i^T\matr{L}_i=\matr{K}_i^{-1},\qquad W_{ii}=1/K_{i,00}.

The one-count floor uses the scales of :eq:`rf-round`. Its diagonal is strictly positive.
It changes efficiency, and can affect bias when the model has a remainder or the weights
depend on the counts. It supplies neither observations nor a covariance for the fitted
parameters. Within each window invert all five modes by diagonal scaling and a symmetric
eigendecomposition. A nonpositive eigenvalue is a numerical failure. For uncertainties
use shared cell perturbations as in :eq:`rf-probe-cells`.

**Definition:** working weights for this validation, distinct from expected-light weighting.
**Proof:** ``tests/theory/test_refine_iteration.py::test_working_weight`` (positive form and inverse),
``tests/theory/test_refine_iteration.py::test_working_weight_code`` (scaled correlated windows).

**Code:** :func:`anri.refine.solve.whiteners`.

**A diagnostic for weighting by the observed light.** In an uncensored Poisson control let
:math:`\vec a_p` be one photon's contribution to a window, including monitor correction.
Fix the positive floor :math:`\matr{K}_0` independently of the counts for this argument.
Let :math:`\matr{K}=\matr{K}_0+\sum_p N_p\vec a_p\vec a_p^T`,
:math:`\matr{W}=\matr{K}^{-1}`, and :math:`l_p=\vec a_p^T\matr{W}\vec a_p`.
Even with an exact mean, a fixed design and a fixed Jacobian :math:`\matr{J}`, the score at
the truth need not have zero expectation. With :math:`N_p` independent and
:math:`\operatorname E N_p=\lambda_p`,

.. math::
    :label: rf-weight-score

    \operatorname{E}\left[\matr J^T\matr W\sum_p\vec a_p(N_p-\lambda_p)\right]
      =-\sum_p \lambda_p \matr J^T\operatorname E
           \left[\matr W\vec a_p\,\frac{l_p}{1+l_p}\right].

Indeed :math:`n\,{\Pr}(N_p=n)=\lambda_p{\Pr}(N_p=n-1)`, so weighting the first term by
:math:`N_p` amounts to adding one photon in the inverse, then multiplying by :math:`\lambda_p`.
Multiplying :math:`\matr W\vec a_p/(1+l_p)` by the updated covariance gives :math:`\vec a_p`.
This is a per-window identity. Linearity adds it over overlapping windows. It predicts the largest
fractional change in the inverse along a photon's feature vector when that photon is influential,
as can occur in weak tails. The measured median in :eq:`rf-working-weight` adds another
dependence. The identity gives neither the sign of a strain error nor a bias correction for a
nonlinear estimate.

Use :eq:`rf-box-cov` with a **fixed** expected-light map to isolate the effect. For uncensored
Poisson counts accumulate :math:`\sum_p\hat\lambda_p\vec a_p\vec a_p^T` with the same reader,
using the rendered expected counts in place of observed counts in *both* the data and variance
inputs of :eq:`rf-working-weight`. Only the resulting weight is used. Keep the actual data on
the right hand side. For an independent weight the left side of :eq:`rf-weight-score` is
zero by centring, for any fixed map, including a misspecified one. Compare the simulated mean
(a diagnostic available only on a phantom) and the prediction rendered from the index
(the usable estimate). This independence is conditional on a separate index in a repeated-noise
control. It does not hold in general for an index from the same observation. This argument
does not extend to cells subject to a cut.

**Proof:** ``tests/theory/test_refine_iteration.py::test_weight_score`` (Poisson shift,
inverse update and score), :eq:`rf-box-cov` (expected-light covariance).

**A geometric isolation check for a subset of a simulation.** A fit of one region
against the original multi-grain scan omits light from other indexed regions. Check how
the results change if a window is used only when every point in its doubled support is
closer to its own nominal reciprocal vector :math:`u` than to any indexed vector :math:`v`
outside the region. Use the fixed windows in the same frame as the readings. Let
:math:`c` be a window centre, :math:`W` its original covariance, and :math:`r` the numerical
reach. With :math:`d=v-u` and :math:`z^T W^{-1} z\le(2r)^2`,

.. math::
    :label: rf-isolate

    \min_z\big(\|c+z-v\|^2-\|c+z-u\|^2\big)
       = d^T(v+u-2c)-4r\sqrt{d^T W d} .

Subtract the squares. The variable part is :math:`-2d^Tz`, minimised at
:math:`z=2r Wd/\sqrt{d^TWd}` by Cauchy-Schwarz, with value zero when :math:`d=0`.
It suffices to check points within
:math:`\|u-c\|+4r\sqrt{\lambda_{\max}(W)}` of :math:`c` by two triangle inequalities.
A positive minimum tests geometric separation of the selected index. It cannot certify
the origin of an observed count. In particular a missing candidate or a long tail can cross
this bisector.

**Filter (diagnostic only).** Excluding the failing windows removes information and
may alter the sensitivity to model error. Apply the same decision at both widths before
fitting. Zero the complete residual block and its tangent for such a window, retaining
all sources of the fitted region in every remaining equation. Test rank again. Also
report the fit using all windows, including failures. Do not equate any lattice parameters
within the selected set or infer isolation from agreement alone.

**Proof:** ``tests/theory/test_refine_iteration.py::test_isolate`` (support function and
search radius), ``tests/theory/test_refine_iteration.py::test_isolate_code`` (anisotropic
support, ties, multiple centres).

**Code:** :func:`anri.refine._iterate._isolated`.

**Testing the effect of censoring with an indexed start.** This is a diagnostic on a specified
expected-light field. Let :math:`\matr F` be the fixed reading matrix of :eq:`rf-box-cov`, including
the inverse monitor multiplier. Use the full expected count :math:`\lambda_p` in raw photons at
pixel and frame :math:`p`. All contributors are added before the cut and grouping. For a field
:math:`\vec l` define :math:`D_p(\vec l)=l_p-\operatorname E_{\vec l}r_p` and
:math:`v_p(\vec l)=\operatorname{Var}_{\vec l} r_p` by :eq:`rec-expected`. A nonnegative
fixed prediction :math:`\vec l` can be computed by the same renderer as the observations, with
the positions, intensities and spreads of the index. Then

.. math::
    :label: rf-frozen-loss

    \tilde{\vec T}=\matr F(\vec r+\vec D(\vec l)),\qquad
    \operatorname E_{\vec\lambda}\tilde{\vec T}-\matr F\vec\lambda
       =\matr F\left(\vec D(\vec l)-\vec D(\vec\lambda)\right),\qquad
    \operatorname{Cov}_{\vec\lambda}\tilde{\vec T}=\matr F\matr C(\vec\lambda)\matr F^T.

Subtract the complete-light expectation and centre the result. A fixed translation of the
statistics has zero variance. Do not divide a missing pixel among contributors or assume that
its count was zero. Keep the separately predicted deficit so the sensitivity to this
translation can be checked. For a pure cut with no grouping, the absolute residual per cell is
at most :math:`\kappa_c` of :eq:`rf-cut-bound` since both deficits are in the same interval.
For :math:`c=1` the residual is
:math:`l_p e^{-l_p}-\lambda_p e^{-\lambda_p}`. Even a perfectly known cut leaves a
bias if the predicted field misplaces the tails. For a group rule the pure-cut bound no longer
applies. The fixed-field expectation formula requires independence from the measurement, which
is exact in repeated measurements of a phantom with one separately computed index. If the
same counts were indexed, the dependence of both terms on the data is additional uncertainty.

For one column :math:`\vec a_p` of :math:`\matr F`, a single pass through the predicted cells
accumulates complete light :math:`l_p\vec a_p`, the deficit :math:`D_p(\vec l)\vec a_p`,
the diagonal-cell contribution :math:`v_p(\vec l)\vec a_p\vec a_p^T` to each window's working
covariance and, optionally, :math:`z_p\sqrt{v_p(\vec l)}\vec a_p` to the probes. At :math:`l_p=0`
all four terms vanish. At a positive :math:`l_p` the implementation reuses the full light
reading with multipliers :math:`D_p/l_p`, :math:`v_p/l_p^2` and :math:`z_p\sqrt{v_p}/l_p`.
Floating-point cancellation in :eq:`rec-expected` near an empty group can give a negative
variance or a mean outside :math:`[0,l_p]`. Projecting those two numbers onto their known
intervals cannot enlarge their absolute errors, since the true values lie inside.
With independent cells and a correct fixed field these probes estimate the same covariance
as in :eq:`rf-frozen-loss`, including overlap between windows. With grouping they omit
:math:`C_{pq}` for :math:`p\ne q`, so are only a scale. Do not use this scale to certify
a width comparison. With no cut or grouping, :eq:`rf-probe-cells` needs no predicted field.

**Proof:** ``tests/theory/test_refine_iteration.py::test_frozen_loss`` (residual and covariance,
Poisson loss and shared signs), ``tests/theory/test_refine_iteration.py::test_frozen_loss_code``
(measured and monitored readings), :eq:`rec-expected` (cut and grouping).

**Code:** :func:`anri.refine.reading._read_block`. The off-diagonal terms within a group are
outside this calculation.

**Cost in faint tails of the predicted field.** The grouped pilot needs a
five-by-five set of Poisson probabilities for every predicted cell, even where a
cell's contribution to the recorded moments is negligible. For :math:`c\ge1`
let :math:`\epsilon=2^{-52}` and
:math:`a=2^{-\lceil52/c\rceil}`. Evaluate the grouping probabilities on the
sublist with :math:`l_p>a`. Retain every original :math:`l_p` in the complete
statistics, including the deficit. On the complement take the predicted
recorded moments to be zero. For :math:`c=0` omit only zero light. This
approximation is restricted to *predictions*. It never removes observed cells.
With hats denoting the approximation and :math:`\rho=24a\epsilon/(c+1)!`,

.. math::
    :label: rf-pilot-tail

    \begin{array}{c|cc}
     & |\widehat D_p-D_p|&|\widehat v_p-v_p|\\ \hline
     l_p\le a & l_p\epsilon/c! & (c+1)l_p\epsilon/c!\\
     l_p>a & l_p\rho & (l_p+3l_p^2)\rho
    \end{array}
    \quad\text{(upper bounds).}

For a Poisson variable of mean :math:`l`, counting unordered subsets of
:math:`j` photons gives :math:`P(N\ge j)\le\operatorname E\binom Nj=l^j/j!`.
For the first line bound the first and second raw recorded moments before
grouping by :math:`l P(N\ge c)` and
:math:`l P(N\ge c)+l^2 P(N\ge c-1)`.
For the second, couple both predictions with the same counts, erasing the
omitted neighbours only in the approximate recording. By :eq:`rec-reach` a
change requires an above-cut count on at least one of at most 24 omitted
neighbours. Its probability is bounded by the union bound :math:`\rho`,
independently of the centre count. Thus the raw first and second moments change
by at most :math:`l_p\rho` and :math:`(l_p+l_p^2)\rho`. The two means lie
in :math:`[0,l_p]`. Their squares therefore differ by at most
:math:`2l_p^2\rho`. Pre-multiplying the bounds by the absolute reading
coefficients (their squared products for the covariance) bounds a sum, without
a relative error claim on a cancellation. These are truncation bounds before
floating-point rounding. They give no bound on a wrong pilot.

**Proof:** ``tests/theory/test_refine_iteration.py::test_pilot_tail``
(Poisson factorial moments, shifted counts and variance),
``tests/theory/test_refine_iteration.py::test_pilot_tail_code``
(threshold, isolated triples and retained light).

**Code:** :func:`anri.refine.reading._recording_chunks`.

**How much light supports an indexed population?** A diagnostic at *fixed* reciprocal means
can include all the indexer's populations, even if some have no separate signal. Use only the
window counts for this test. By :eq:`rf-central-gaussian` their predictions are exactly
:math:`\matr{P}\vec{V}` at fixed means and do not depend on :math:`\matr{D}`. Column :math:`j`
adds every mass coefficient of population :math:`j`. For count weights :math:`\matr{W}>0` fixed
during this test, let :math:`\matr{N}=\matr{P}^T\matr{W}\matr{P}` and
:math:`\vec{b}=\matr{P}^T\matr{W}\vec{T}_0`. Report the signed solution where determined.
The physically nonnegative solution of the same quadratic obeys

.. math::
    :label: rf-conditional-volume

    \ker\matr{N}=\ker\matr{P},\qquad
    \vec{V}\ge0,\quad\vec{z}=\matr{N}\vec{V}-\vec{b}\ge0,\quad V_i z_i=0,\qquad
    F(\vec{V}+\vec{u})-F(\vec{V}) =
    \vec{z}^T\vec{u}+\tfrac12\vec{u}^T\matr{N}\vec{u},

where :math:`F=\|\matr{W}^{1/2}(\matr{P}\vec{V}-\vec{T}_0)\|^2/2`. At a minimum, feasible
positive coordinate perturbations give nonnegative derivatives, and a negative perturbation is
also possible on a positive coordinate, giving zero there. Conversely, for any feasible displacement
the linear term is nonnegative by these conditions. The quadratic term is strictly positive in every
nonzero direction when the columns are independent. Check the smallest eigenvalue of the column
correlation before solving, as in :eq:`rf-joint-rank`. For :math:`\matr{N}=\matr{L}\matr{L}^T`
the same quadratic up to a constant is
:math:`|\matr{L}^T\vec{V}-\matr{L}^{-1}\vec{b}|^2/2`.

At zero volume all fifteen deformation columns vanish. Report the conditional volume and its
derivative at the boundary, with no inferred orientation or strain there. A boundary at the
indexed means cannot certify absence at other orientations. A small positive fit cannot establish
a resolved extra population either. This diagnostic never changes the list of populations.

**Proof:** ``tests/theory/test_refine_iteration.py::test_conditional_volume`` (quadratic differences,
joint null space, triangular reduction and zero-volume columns).

**Code:** :func:`anri.refine._iterate._volumes` is a fit, checked at the software and validation levels.

**Joint rank.** For one isolated source with nonzero weight, drop the instrument correction temporarily.
Divide the last four statistics by the first. They give :math:`\vec{l}` and :math:`d` directly.
The count then determines :math:`V` if the reading has nonsingular derivative in :math:`\vec{g}`.
Without parallax, :eq:`rf-omega-response` gives determinant :math:`1-\kappa` at a simple crossing.
These five rows measure precisely the five projections in :eq:`rf-central-response`. The required spans
for all sixteen columns are therefore those of :eq:`rf-identify`. For the actual instrument or overlapping
windows use the full Jacobian. Let :math:`\matr{J}_i` be the sum of the pair derivatives in their population
columns and :math:`\matr{L}_i` the fixed whitener of this solve. Then

.. math::
    :label: rf-joint-rank

    \matr{H}=\sum_i\matr{J}_i^T\matr{L}_i^T\matr{L}_i\matr{J}_i,\quad
    \ker\matr{H}=\bigcap_i\ker(\matr{L}_i\matr{J}_i),\quad
    \matr{C}=\matr{S}_H^{-1}\matr{H}\matr{S}_H^{-1},\quad
    (\matr{S}_H)_{aa}=\sqrt{H_{aa}}.

Indeed :math:`\vec{x}^T\matr{H}\vec{x}=\sum_i|\matr{L}_i\matr{J}_i\vec{x}|^2`. A zero column is immediately
unseen. Otherwise the joint linearisation is injective exactly when the reported smallest eigenvalue of
the column correlation :math:`\matr{C}` is positive. Equal columns still have the difference in the null
space. Conditioning is distinct from sampling uncertainty, which needs :eq:`rf-probe-cells` even when
the scaled matrix has full rank. Grouping windows with the same list of contributing sources merely
stacks their rows for a matrix product. Two contributions of the same population in one window must
still enter **before** squaring, including their cross terms.

**Proof:** ``tests/theory/test_refine_iteration.py::test_joint_rank`` (the normalised features,
the exact sixteen-column rank for a spanning set, the lost directions and the sum of squares).

**Reading a physical result.** For a sub-volume with direct right polar decomposition
:math:`\matr{R}\matr{U}`, the reciprocal basis is dual to the direct one. Hence
:math:`\matr{F}=\matr{R}\matr{U}^{-1}` with :math:`\matr{U}` positive definite. In the indexed
reference and in the current sample axes respectively,

.. math::
    :label: rf-effective-stretch

    \matr{C}=\matr{M}^T\matr{M}+\matr{D}=\langle\matr{U}^{-2}\rangle,\qquad
    \matr{Q}=\operatorname{polar}(\matr{M}),\qquad
    \varepsilon_{\rm ref}=\matr{C}^{-1/2}-\matr{I},\qquad
    \varepsilon_{\rm sample}=\matr{Q}\varepsilon_{\rm ref}\matr{Q}^T.

It recovers a common right stretch exactly for any distribution of rotations. When stretch varies it
reports the effective strain of the metric. The polar factor composes on the left of the indexed
orientation. Its relation to a rotation mean is given by :eq:`rf-polar`. Require positive volume,
positive determinant of the mean and positive definite metric for the joint readout.

**Proof:** ``tests/theory/test_refine_iteration.py::test_effective_stretch`` (reciprocal basis duality),
``tests/theory/test_refine_iteration.py::test_effective_stretch_code`` (oblique principal axes and
two distinct rotations at common stretch).

**Code:** :func:`anri.refine._iterate._readout`.

**Shared noise in the reported rotation and strain.** For a full-rank stationary fit let
:math:`\matr{Z}` have one column of :eq:`rf-probe-cells` per probe, already read through
the same windows as the observations. At fixed working weights use the linearised estimate
:math:`\delta\vec{x}=\matr{H}^{-1}\matr{J}^T\matr{L}^T\matr{L}\matr{Z}`, column by column.
This is the tangent model's response. It excludes both the derivative of the weights and
the residual times the second derivative of the prediction. It is exact for a linear
model with fixed weights. Use the same signs per input cell in the two fits of
:eq:`rf-width-check`. Their probe *difference* includes the common noise.
For :eq:`rf-conditional-volume` apply this to the signed count solution only.
At a boundary the nonnegative fit has a different sampling law.

To propagate a column through :eq:`rf-effective-stretch`, write
:math:`\matr{M}=\matr{Q}\matr{U}`, :math:`\matr{C}=\matr{M}^T\matr{M}+\matr{D}=\matr{R}^2`,
:math:`\matr{A}=\matr{R}^{-1}` with symmetric positive definite factors.
Differentiate :math:`\matr{Q}^T\matr{Q}=\matr{I}` so :math:`\matr{\Omega}=\matr{Q}^T\delta\matr{Q}`
is skew. The skew part of :math:`\matr{Q}^T\delta\matr{M}` eliminates :math:`\delta\matr{U}`.
For a symmetric positive factor :math:`\matr{T}` let
:math:`\mathcal{S}_{\matr{T}}(\matr{X})=\matr{T}\matr{X}+\matr{X}\matr{T}`. Then

.. math::
    :label: rf-readout-probes

    \begin{aligned}
    \mathcal{S}_{\matr{U}}(\matr{\Omega})&=\matr{Q}^T\delta\matr{M}-\delta\matr{M}^T\matr{Q},
        &[\delta\vec{\theta}]_\times&=\matr{Q}\matr{\Omega}\matr{Q}^T,\\
    \mathcal{S}_{\matr{R}}(\delta\matr{R})&=\delta\matr{M}^T\matr{M}+\matr{M}^T\delta\matr{M}+\delta\matr{D},
        &\delta\matr{E}&=\matr{Q}(\matr{\Omega}\matr{A}-\matr{A}\matr{\Omega}
              -\matr{A}\delta\matr{R}\matr{A})\matr{Q}^T .
    \end{aligned}

In an eigenbasis of :math:`\matr{T}`, divide the right hand side entrywise by
:math:`t_i+t_j`. This works also at equal eigenvalues, in particular on an unstrained crystal.
The three turn coordinates are sample-frame radians. No correlation between components is
removed. The mean outer product of the propagated probes gives the nine-component covariance.

**Proof:** ``tests/theory/test_refine_iteration.py::test_readout_probes`` (differentiate a
polar decomposition and a symmetric square directly),
``tests/theory/test_refine_iteration.py::test_readout_probes_code`` (prescribed perturbations
including degeneracy), ``tests/theory/test_refiner.py::test_probe_cells`` and
``tests/theory/test_refiner.py::test_width_check`` (shared noise).

**Code:** :func:`anri.refine._iterate._readout_probes`. The stochastic estimates use
:func:`anri.refine.reading._statistics` and :func:`anri.refine._iterate._probes`.
They are sampled statistics, checked by comparing paired readings and repeated noise realisations.

**Comparing two readouts.** Use the same indexing basis, instrument and cell signs at both
widths. For one population write :math:`\Delta\matr Q=\matr Q_2-\matr Q_1` and let
:math:`\theta\in[0,\pi]` be the relative rotation angle. With the sample-frame rotation probes
:math:`\vec u_{ir}` in :eq:`rf-readout-probes` and :math:`n` probes, use

.. math::
    :label: rf-width-readout

    d_Q=\|\Delta\matr Q\|_F/\sqrt2=2\sin(\theta/2),\qquad
    e_Q^2=\frac{1}{2n}\sum_r\|[\vec u_{2r}]_\times\matr Q_2-
                                      [\vec u_{1r}]_\times\matr Q_1\|_F^2,\qquad
    e_{ij}^2=\frac1n\sum_r(\delta E_{2r,ij}-\delta E_{1r,ij})^2 .

Expand the square and use the relative rotation's trace :math:`1+2\cos\theta`.
The second term measures the rms noise of the *matrix difference*, which remains meaningful
even when the two estimates coincide. It follows by differentiating each rotation, without
differentiating a norm at zero. Compare :math:`d_Q` and the absolute changes of the six
independent strain components with their own rms noise times the requested multiplier
:math:`z`. This is a diagnostic. In particular :math:`e_Q` is not the standard deviation of
a scalar Gaussian. No simultaneous coverage level or detection threshold is assumed. Require
both fits to have converged with valid readouts before using this check.

**Proof:** ``tests/theory/test_refine_iteration.py::test_width_readout`` (trace, differential
and common noise), ``tests/theory/test_refine_iteration.py::test_width_readout_code`` (finite
relative rotation and shared perturbations).

**Code:** :func:`anri.refine._iterate._width_change`.

**Beam and angular window scales.** For a stationary dty let
:math:`\vec a,\vec b,\vec g` be as in :eq:`rf-omega-response` at the indexed crossing,
:math:`r=|\vec a\times\vec x|` the voxel's radius from the axis, :math:`\matr P` the
window precision and :math:`s` the indexer's per-axis rms spread in radians. A differential
turn :math:`\vec v` gives :math:`d\vec g=-[\vec g]_\times\vec v`. For these controls report

.. math::
    :label: rf-scale-diagnostic

    h=\frac{|\vec g\times\vec b|}{|\vec b^T(\vec a\times\vec g)|},\qquad
    W^{-2}=\lambda_{\max}([\vec g]_\times^T\matr P[\vec g]_\times),\qquad
    \kappa_b=s\,rh/\sigma_b,\qquad
    \kappa_w=\sqrt{s^2+e^2}\max(W^{-1},rh/\sigma_b).

The maxima over unit turns of the absolute angular motion and the displacement in window
units are :math:`h` and :math:`1/W` by Cauchy-Schwarz and the Rayleigh quotient respectively.
These local scales include the actual scan axis. The first is :math:`1/|\sin\eta|` for
an untilted axis. The count check for the beam alone after recentering in
:eq:`rf-window-width` is :math:`\sqrt N\kappa_b^2/2\le1`. Report its value using the
indexed photon scale of the box and the two scales above for each reflection. The spread
from the index is a diagnostic input. These local values are not a bound for unknown
tails, a finite rotation through a tangent crossing, or other populations' light in the box.

**Proof:** ``tests/theory/test_refine_iteration.py::test_scale_diagnostic`` (differentiating
a turn and maximising its effects), ``tests/theory/test_refine_iteration.py::test_scale_diagnostic_code``
(tilted geometry and an anisotropic window).

**Code:** :func:`anri.refine.boxes._scales`.

**Starting without a known frame phase.** For a numerical starting point, average the *model*
over a uniform shift of the bin grid by one period. This integrates every nonconstant Fourier
harmonic to zero. For the residual displacement use the upper bound

.. math::
    :label: rf-phase-start

    \overline{\operatorname{E}u}=0,\quad\bar\kappa=0,\quad
    \overline{\operatorname{E}u^2}=h^2/12,\qquad
    \overline{(\operatorname{E}u)^2}\le\overline{\operatorname{E}u^2}.

These follow by period-averaging :eq:`rf-omega-saw` and the squared sawtooth, and by nonnegative
conditional variance. The starting problem uses the pooled displacement variance and the weight
in :eq:`rf-omega-mean-error` with :math:`h^2/12` in place of its phase variance. This is a working
weight for the initialisation. It makes no claim that phases are random in the experiment. Return to
the measured phases, the instrument floor and the original weights for the fit and its rank test.
Report the final undamped decrement. The start alone is unsuitable for reporting sub-frame precision.

**Proof:** ``tests/theory/test_refine_iteration.py::test_phase_start`` (period average and conditional variance),
``tests/theory/test_refine_iteration.py::test_phase_start_code`` (units and direction on a tilted axis).

**Code:** :func:`anri.refine._iterate._initial_variance`.

**Restoring the frame phase in stages.** A jump from :eq:`rf-phase-start` to a sharp kernel can
reach a different local minimum. For initialisation only, translate the grid by an independent
normal shift :math:`\delta` of standard deviation :math:`e`. Its mean-square shift is a numerical
parameter and does not broaden the physical diffraction profile. The reading is
:math:`X-u(X+\delta)` with :math:`u` the periodic rounding error. It is not the reading of a
photon displaced by :math:`\delta`. Conditioning on :math:`X+\delta` gives
:math:`\operatorname{Cov}(X,u)=v\kappa(v+e^2)` for incident variance :math:`v`.
If :math:`\rho` is the fraction of the fundamental harmonic retained, then

.. math::
    :label: rf-restore-phase

    \rho=\exp(-2\pi^2 e^2/h^2),\qquad
    b_k(v+e^2)=\rho^{k^2}b_k(v),\qquad
    \operatorname{Var}(X-u(X+\delta))=v(1-2\kappa(v+e^2))+\operatorname{Var}_{v+e^2}u.

Use the same :math:`v` in :eq:`rf-rounded-coordinates`'s linear covariance, adding :math:`e^2`
only in the harmonics. For a continuous route between the two working weights use the convex
combination of their covariances with coefficients :math:`1-\rho,\rho`, positive definite
after the same count floor is added. This is a choice of optimisation path. Intermediate
weights and solutions give no physical uncertainty estimate. Retain the objective and reason
for stopping at each stage. The reported fit always uses :math:`\rho=1` and its original weights,
rank and tolerance. Compare competing initialisations on this objective. A stationary point
with a larger objective is not equivalent to a better one merely because its rank is full.

**Proof:** ``tests/theory/test_refine_iteration.py::test_restore_phase`` (Gaussian shift and
projection), ``tests/theory/test_refine_iteration.py::test_restore_phase_code`` (independent
rounded moments at a nonzero shift).

**Code:** :func:`anri.refine._iterate._rounded`. The path is part of the estimator.

**Restarts and the doubled width.** First fit both widths independently from the index.
If only one fit converges, its fitted moments also give a starting point for the other
one. Retry that width on its own full objective, measured phase and original tolerances.
Retain the first attempt, including its history and cause of failure. No step or normal
matrix combines widths. Starting at the other width changes which stationary point can be
reached, so record the restart when reporting the width check. A stationary point reached
from this start is no guarantee of uniqueness. For a profile comparison a converged moment
solution may initialise :math:`V` and :math:`\matr M`, with a stated initial covariance
for each population. Do not equate :math:`\matr D` to :math:`\matr S`. A proposed start has
no evidential weight of its own.

**The accepted step.** For the data :math:`\vec{T}`, define the whitened residual
:math:`\vec{r}=\matr{L}(\vec{T}-\sum_j\vec{p}_{:j})` and :math:`\matr{A}=\matr{L}\matr{J}`.
An undamped step solves the original linear least squares problem. To shorten a step in poorly
measured directions during the iteration, take :math:`\lambda\ge0` and solve

.. math::
    :label: rf-joint-step

    (\matr{H}+\lambda\matr{S}_H^2)\vec{s}=\vec{b}=\matr{A}^T\vec{r},\qquad
    |\vec{r}|^2-|\vec{r}-\matr{A}\vec{s}|^2
      =2\vec{s}^T\vec{b}-\vec{s}^T\matr{H}\vec{s}
      =|\matr{A}\vec{s}|^2+2\lambda|\matr{S}_H\vec{s}|^2.

A nonzero step gives a descent direction when :math:`\matr{H}` has full rank. Evaluate the entire new
prediction before accepting a decrease. An individual turn's improvement in :eq:`rf-turn-search` need
not survive simultaneous moves. Damping changes the route to a stationary point. It gives no global
convergence guarantee. Check the undamped decrement :math:`\vec{b}^T\matr{H}^{-1}\vec{b}` at the returned
point. This is the squared norm of the projection of the residual onto the whitened tangent space.
A run that exhausts its step budget, leaves the model's domain or cannot resolve the rank must report failure.
No damped inverse is used for uncertainties.

**Proof:** ``tests/theory/test_refine_iteration.py::test_joint_step`` (differentiate the local objective,
substitute its normal equations and prove the projection is symmetric and idempotent).

**Curvature left out by Gauss-Newton.** For :math:`\Phi=\vec r^T\vec r/2`,
:math:`\nabla\Phi=-\vec b` and
:math:`\nabla^2\Phi=\matr H+\sum_i r_i\nabla^2r_i`. The second term is zero at a perfect
fit. Where the undamped normal matrix has a small eigenvalue even a small residual can matter.
For instance damping by :math:`\lambda` reduces the linear step in a scaled eigendirection of
eigenvalue :math:`h` by the factor :math:`h/(h+\lambda)`, regardless of which direction
required shortening. To correct the curvature along a measured step use secants of the *whole*
objective. Starting each time from :math:`\matr B=\matr H^{-1}`, apply the inverse BFGS update
in chronological order to the most recent accepted steps. Write
:math:`\vec s=\vec x_{\rm new}-\vec x_{\rm old}`, :math:`\vec y=\vec b_{\rm old}-\vec b_{\rm new}`
and keep an update only for :math:`d=\vec s^T\vec y>0`. Require symmetry, a positive quadratic
form and the secant :math:`\matr B_+\vec y=\vec s`. Split a covector as
:math:`\vec z=\vec z_\perp+\alpha\vec y`, where
:math:`\alpha=\vec s^T\vec z/d` and :math:`\vec s^T\vec z_\perp=0`.
On that perpendicular subspace preserve the old bilinear form. The secant kills the cross
term and fixes the last term. Thus

.. math::
    :label: rf-secant

    \vec z^T\matr B_+\vec z=\vec z_\perp^T\matr B\vec z_\perp+\alpha^2 d,\qquad
    \matr B_+\vec z=\vec u+\vec s(\alpha-\vec y^T\vec u/d),\qquad \vec u=\matr B\vec z_\perp .

This is strictly positive for nonzero :math:`\vec z`. The second equality follows by differentiating
the first with respect to :math:`\vec z`. Apply the perpendicular projections newest first, solve
with the current undamped normal, then return oldest first. A bounded history saves storage and
leaves the objective, rank test, stopping criterion and reported uncertainties unchanged.
For :math:`\vec p=\matr B_+\vec b` the directional derivative is
:math:`-\vec b^T\vec p<0` away from stationarity. Starting at one, halve the step length :math:`t`
until volumes are positive and :math:`\Phi(\vec x+t\vec p)\le\Phi(\vec x)-t\vec b^T\vec p/4`.
Differentiability in the interior guarantees this for sufficiently small positive :math:`t`
in exact arithmetic. Failure to resolve a decrease is reported. There is no global minimum guarantee.

**Proof:** ``tests/theory/test_refine_iteration.py::test_secant`` (objective Hessian, decomposition,
secant and positive form), ``tests/theory/test_refine_iteration.py::test_secant_code``
(composition against explicit full inverse updates).

**Code:** :func:`anri.refine._iterate._secant`. The iteration is an estimator, tested by recovery
from rendered measurements.

**Screening a proposed step.** In the profile fits with fixed or free spread, an inverse
update can carry a large step from an earlier, very different curvature. Let
:math:`\Phi` be the negative composite log likelihood. Write the tangent model
of its change as
:math:`q(\vec p)=\vec p^T\matr H\vec p/2-\vec b^T\vec p`, with
:math:`\vec b=-\nabla\Phi` and positive definite :math:`\matr H`. Check the
same sufficient decrease as in :eq:`rf-secant` on this model before a full trial.
For :math:`\matr H=\matr S_H\matr U\Lambda\matr U^T\matr S_H`,

.. math::
    :label: rf-profile-screen

    q(\vec p)\le-\vec b^T\vec p/4
    \iff 2\|\Lambda^{1/2}\matr U^T\matr S_H\vec p\|^2\le3\vec b^T\vec p,\qquad
    q(\matr H^{-1}\vec b)=-\vec b^T\matr H^{-1}\vec b/2.

Expanding the quadratic gives the equivalence. If the proposed secant fails
this test, use the undamped normal step, which satisfies it. Then check
feasibility and, if necessary, solve the full constrained quadratic below.
This choice only changes the proposed direction. The nonlinear objective must
still decrease sufficiently, with the full undamped stationarity test at the
final point. The model inequality does not guarantee a saving. For example
with curvature :math:`h`, a scalar secant inverse :math:`r/h` for :math:`r>0`
and nonzero score, the quadratic requires :math:`t\le3/(2r)`. At :math:`r=128`
the secant therefore needs seven halvings on this quadratic while the normal
step needs none. A true objective flatter than its model can accept longer steps.

**Proof:** ``tests/theory/test_refine_iteration.py::test_profile_screen``
(expansion, optimal trial and halvings),
``tests/theory/test_refine_iteration.py::test_profile_screen_code``
(retained and replaced directions with exact binary inputs).

**Code:** :func:`anri.refine._iterate._direction`.

**Choosing the initial inverse for a profile step.** A sequence of
short accepted steps can indicate missing curvature in the tangent model.
For the last accepted pair :math:`\vec s,\vec y` of :eq:`rf-secant`,
let :math:`\matr H` be the new full-rank tangent normal and
:math:`\matr B=\matr H^{-1}`. When :math:`\vec s^T\vec y>0` choose a
scalar by matching the observed step in the norm of the tangent model.

.. math::
    :label: rf-profile-scale

    \gamma_*=\frac{\vec s^T\vec y}{\vec y^T\matr B\vec y},\qquad
    \|\vec s-\gamma\matr B\vec y\|_{\matr H}^2
       =\|\vec s-\gamma_*\matr B\vec y\|_{\matr H}^2+
       (\gamma-\gamma_*)^2\vec y^T\matr B\vec y,\qquad
    \vec y^T\matr B\vec y=
       \|\Lambda^{-1/2}\matr U^T\matr S_H^{-1}\vec y\|^2.

Substitute the inverse and complete the square. For trials with
:math:`0<\gamma\le 1` the minimiser is :math:`\min(1,\gamma_*)`.
With no positive pair use one. Use :math:`\gamma\matr B` in the
perpendicular subspace of :eq:`rf-secant` before **all** stored updates.
The positive-form and descent arguments there still apply. In particular
if the actual objective is quadratic with curvature
:math:`a\matr H` for fixed :math:`a>1`, every nonzero pair gives
:math:`\gamma=1/a`. Each inverse update then leaves this exact inverse
unchanged. The next unrestricted proposal minimises the quadratic,
even if the direction changes. A single scale cannot in general correct
different curvature errors in different directions. It can slow steps if
the curvature changes between trials. Keep the tests of
:eq:`rf-profile-screen` and the full nonlinear objective. Do not rescale
the rank, decrement, constrained normal or error propagation.

For the profile iteration start with unit scaling. Activate this scale
for subsequent proposals after the first finite, feasible trial fails
the sufficient decrease test. With :math:`d=\vec b^T\vec p>0`,
write its measured change as :math:`-td+t^2 h_t/2`. Failure implies
:math:`2t h_t>3d` in exact arithmetic, by the same expansion as
:eq:`rf-profile-screen`. This detects a proposal whose *measured*
curvature is too large for the step even when its model passed.
An initial trial shortened for feasibility alone does not establish
that inequality. A restart resets the scale and the stored secants.
For comparison, also test unit scaling throughout and scaling from the
first positive pair. The trigger is a choice of optimisation path.

**Proof:** ``tests/theory/test_refine_iteration.py::test_profile_scale``
(projection, inverse and quadratic case),
``tests/theory/test_refine_iteration.py::test_profile_scale_code``
(composition including an unchanged direction and a capped factor).

**Code:** :func:`anri.refine._iterate._direction`,
:func:`anri.refine._iterate._secant`.

**Keeping the measured curvature in the interior.** A residual can make
the objective either steeper or flatter than its tangent model. For
example take the two residuals :math:`(u x,a+v x^2/2)` at a stationary
point :math:`x=0`, with :math:`u\ne 0`. Let :math:`H` be the tangent
normal and :math:`K` the exact second derivative there. In the local
quadratic with :math:`K>0` a nonzero secant learns the inverse
:math:`1/K` in one dimension. For a score :math:`b\ne 0`,

.. math::
    :label: rf-profile-measured

    H=u^2,\quad K=u^2+av,\qquad
    p=b/K,\qquad
    \frac{H p^2}{b p}=\frac H K,\qquad
    \frac{K p^2}{b p}=1.

Thus :eq:`rf-profile-screen` can discard an exact local correction
when :math:`0<K<2H/3`. In a different direction with :math:`K>3H/2`
the replacement by the tangent step can itself require shortening.
For an alternative on the interior, keep the positive inverse updates
of :eq:`rf-secant`. They minimise the model with the inverse of the
updated matrix as its curvature, since :math:`\matr B_+^{-1}\vec p=\vec b`.
In this model the last ratio is always one. The volume guard still
applies. Always test actual decrease. This choice makes no assertion
that the secants give the true curvature, and does not change the
rank, uncertainty or undamped stopping test. With a free covariance
this alternative applies only to interior proposals. On a face or
if the proposed covariance is inadmissible, solve the original
tangent cone problem below. Its certificate still uses the tangent
normal. Feasibility and actual loss are checked on each trial.

**Proof:** ``tests/theory/test_refine_iteration.py::test_profile_measured``
(residual Hessian, secant and both rejection cases),
``tests/theory/test_refine_iteration.py::test_profile_measured_code``
(retained secant and volume guard).

**Code:** :func:`anri.refine._iterate._direction`.

**Shortening a rejected trial.** An optional alternative to halving
in :eq:`rf-secant` uses information already paid for. Let
:math:`C(t)=2\Phi(\vec x+t\vec p)` and
:math:`d=\vec b^T\vec p>0`. A failed finite trial at :math:`t>0`
gives :math:`C(t)-C(0)>-td/2` in exact arithmetic. The quadratic
matching both values and the initial derivative has the following
minimiser :math:`t_*`.

.. math::
    :label: rf-profile-shorter

    P(z)=C(0)-2dz+\frac{C(t)-C(0)+2td}{t^2}z^2,\qquad
    \frac{t_*}{t}=\frac{td}{C(t)-C(0)+2td}\in(0,2/3).

If the restriction is quadratic, this is its exact optimum. In the
interior comparison, clip the ratio to :math:`[1/16,1/2]` to limit
the response to higher derivatives and cancellation. The interval
permits up to four halvings in one evaluation and guarantees at least
one. Halve for infeasible, nonfinite or unresolved trials. The actual
objective must still pass the original check, so a bad prediction
can cost evaluations but cannot waive sufficient decrease. In exact
arithmetic the geometric contraction and the strictly negative
directional derivative imply termination in the interior. These
bounds concern the search, not an accepted displacement or a
physics parameter.

**Proof:** ``tests/theory/test_refine_iteration.py::test_profile_shorter``
(interpolation, rejection bound and quadratic optimum),
``tests/theory/test_refine_iteration.py::test_profile_shorter_code``
(exact optimum, both caps and indistinguishable objectives).

**Code:** :func:`anri.refine._iterate._shorter`.

**Protecting a profile start.** Far from the solution a large step in a
weakly measured direction can take one volume very nearly to zero.
Then the lattice and spread columns of that population disappear and
positivity can force short steps for the entire map. For a profile
comparison, check the volume entries of the proposed step before the
cone check. If any :math:`2|p_{V_i}|>V_i`, replace the proposal by
:eq:`rf-joint-step`. The reference schedule tries
:math:`\lambda=1,2,4,\ldots` until the test holds. One is the diagonal
of the normal in scaled coordinates. When a single weak direction
triggers this guard, the shift by one can slow many other directions.
Try smaller shifts first as follows.
For :math:`\vec a=\matr U^T\matr S_H^{-1}\vec b` and
:math:`\matr C=\matr U\Lambda\matr U^T`, write :math:`d_i=(S_H)_{ii}`.
Then

.. math::
    :label: rf-profile-volume-step

    \vec p_\lambda=\matr S_H^{-1}\matr U(\Lambda+\lambda\matr I)^{-1}\vec a,
    \qquad
    d_i|p_{\lambda,i}|
    \le\|\matr S_H\vec p_\lambda\|
    \le\frac{\|\vec a\|}{\lambda+\lambda_{\min}(\matr C)},\qquad
    2\vec b^T\vec p_\lambda- \vec p_\lambda^T\matr H\vec p_\lambda
    =\vec b^T\vec p_\lambda+\lambda\|\matr S_H\vec p_\lambda\|^2.

Substitute the factored normal. The first inequality retains one
square in a sum. The second follows by orthogonality and bounding every
denominator by the smallest. Thus for strictly positive volumes and
resolved columns the doubling terminates. The last identity guarantees
sufficient *model* decrease, with positive descent away from stationarity.
For instance a scaled unit diagonal and an otherwise isolated volume
with an undamped step of :math:`-V` give :math:`-V/2` at the first
damping. This preserves measurable lattice columns in that example.

**Proof:** ``tests/theory/test_refine_iteration.py::test_profile_volume_step``
(normal equations, gain and component bounds),
``tests/theory/test_refine_iteration.py::test_profile_volume_step_code``
(coupled columns).

Since the mean eigenvalue of the correlation matrix is one,
:math:`0<l=\lambda_{\min}(\matr C)\le 1` at a resolved step. Try
:math:`l,2l,4l,\ldots` up to (and including) one, shortening the last
doubling if needed. If one fails, continue with the reference schedule.
This is a finite search for a sufficient shift. Individual volume
changes need not decrease monotonically. For each eigenvalue :math:`q`
the multiplier relative to the undamped normal step is

.. math::
    :label: rf-profile-shift

    \frac{q}{q+l}=\frac12+\frac{q-l}{2(q+l)},\qquad
    \frac{q}{q+l}-\frac{q}{q+1}
       =\frac{q(1-l)}{(q+l)(q+1)}\ge 0.

Thus the first shift retains at least half the normal step in every
eigendirection and exactly half in a weakest direction. No small
eigenvalue is removed. Since the rank test requires
:math:`l>n\epsilon\lambda_{\max}(\matr C)\ge\epsilon`, there are at most
:math:`\lceil-\log_2\epsilon\rceil` extra matrix-vector products.
They use the existing factorisation and require no detector evaluation.

The factor two bounds a proposed **change**, with no bound on accumulated
changes. It is an algorithmic choice. It can slow a large correction to
a true volume. A binding covariance constraint can replace the proposal
again with the joint feasible step below. The actual decrease, the rank,
the final certificate and the covariance always use the undamped system.
Report failure if arithmetic cannot find a finite descent direction.
There is no lower limit on an estimated population's fraction. At zero
its lattice is still unidentified.

**Proof:** ``tests/theory/test_refine_iteration.py::test_profile_volume_step``
(normal equations, gain, component bounds and shifted eigenmodes),
``tests/theory/test_refine_iteration.py::test_profile_volume_step_code``
(coupled columns and successive doublings).

**Code:** :func:`anri.refine._iterate._volume_step`.

**A predictor using the light fractions.** An early volume change
can also be bounded before computing the lattice change. Consider a
simulation with fixed spread for this predictor. Partition the resolved
normal of :eq:`rf-profile-rank` into volumes and all remaining columns
:math:`\matr H=\left(\begin{smallmatrix}B&C\\C^T&A\end{smallmatrix}\right)`,
with corresponding score :math:`(\vec g,\vec h)`. At fixed lattices
the model is linear in volumes. Let :math:`f_{pi}` be population
:math:`i`'s fraction of a cell's expected light. For illuminated cells
these fractions sum to one. The log-light derivative with respect to
:math:`V_i` is :math:`f_{pi}/V_i`. Define
:math:`D_i=(\matr B\vec V)_i/V_i` and :math:`\matr D=\operatorname{diag}(D_i)`.
All :math:`D_i` are positive at full rank. Set the volume increment
:math:`a_i` to :math:`g_i/D_i` clipped to :math:`[-V_i/2,V_i/2]`,
then take :math:`\vec z=\matr A^{-1}(\vec h-\matr C^T\vec a)` for the
lattice columns. For :math:`\vec u=(\vec a,\vec z)`,

.. math::
    :label: rf-profile-fractions

    \begin{split}
    D_i V_i^2 &= \sum_p w_p f_{pi},\qquad
    \vec a^T(\matr D-\matr B)\vec a
      =\sum_{i<j} B_{ij}V_i V_j
       (a_i/V_i-a_j/V_j)^2\ge 0,\\
    2\vec b^T\vec u-\vec u^T\matr H\vec u
      &\ge\vec a^T\matr D\vec a+\vec z^T\matr A\vec z
       \ge\tfrac12\vec u^T\matr H\vec u .
    \end{split}

Substitute :math:`B_{ij}=\sum_p w_p f_{pi} f_{pj}/(V_i V_j)`,
using nonnegative weights. A dark cell with zero sensitivity adds
nothing. Expand the pairwise squares. Clipping towards zero gives
:math:`a_i g_i\ge D_i a_i^2`. Substitution of the lattice equation
cancels the two cross terms in the gain. Finally, apply the positive
quadratic form to :math:`(\vec a,-\vec z)` to bound the cross term of
:math:`\vec u`. Thus :math:`3\vec u^T\matr H\vec u\le4\vec b^T\vec u`,
which suffices for the model check of :eq:`rf-profile-screen`. This
uses only a diagonal bound on the volume curvature. No difference of
physical parameters is added to the objective. For example, with
ordinary Poisson cells and measured counts equal to :math:`r` times
the model, the unclipped volume step is :math:`(r-1)\vec V` and the
lattice step is zero, independent of how many sources share cells.

For initialisation on a sharp simulation, compare a single accepted
predictor per specified width with the joint trial of
:eq:`rf-profile-volume-step`. Use the same nonlinear decrease rule,
checking rank of all columns at each width. A width may be repeated.
A pilot fixes the spread to a stated multiple of each site's **own**
indexed spread or to the numerical scale in :eq:`rf-profile-pilot`. It is an optimisation path only. Return to the target
spread model for every parameter estimate, rank and error calculation.
A predictor can still move a lattice away from the useful solution.
Keep the outcomes of alternate starts, including failures.

**Proof:** ``tests/theory/test_refine_iteration.py::test_profile_fractions``
(full curvature, clipping bound, gain and proportional counts),
``tests/theory/test_refine_iteration.py::test_profile_fractions_code``
(coupled volumes and lattice columns).

**Code:** :func:`anri.refine._iterate._fraction_step`.

**An alternative lattice predictor.** The above lattice solve can
amplify a small mismatch of the trial profile in a weak difference of
overlapping populations. Keep the same volume proposal and form
:math:`\vec q=\vec h-\matr C^T\vec a`. Let :math:`\matr A_{ii}`
be a single population's principal lattice block of :math:`\matr A`.
With :math:`\matr H` resolved, these blocks are positive definite.
Use their inverses for the trial only, scaled by a measured light
fraction. For :math:`\vec q\ne 0` put

.. math::
    :label: rf-profile-share-start

    \begin{split}
    \rho_i&=\frac{B_{ii}}{D_i}
          =\frac{\sum_p w_p f_{pi}^2}{\sum_p w_p f_{pi}}\in(0,1],
       &\vec y_i&=\rho_i\matr A_{ii}^{-1}\vec q_i,\\
    t&=\min\left(1,\frac{\vec q^T\vec y}{\vec y^T\matr A\vec y}\right),
       &\vec z&=t\vec y,\qquad
       \vec q^T\vec z\ge\vec z^T\matr A\vec z .
    \end{split}

Substitute the volume derivatives of :eq:`rf-profile-fractions`.
For example a contribution of one third in every illuminated cell
gives :math:`\rho_i=1/3`. The scale compensates the factor from
moving several similar sources at once. The last inequality follows
from the definition of :math:`t` and positivity of both products.
For zero :math:`\vec q` take :math:`\vec z=0`. In the gain expansion
replace :math:`\vec h^T\vec z` by its lower bound
:math:`\vec a^T\matr C\vec z+\vec z^T\matr A\vec z`. The same
descent and screen inequalities hold. This trial can slow motion
of a genuine weak difference. Always restore the joint iteration,
and keep the joint rank and nonlinear decrease tests even on the
predictors. A support with equal fractions at all sites can be
rank deficient. The local blocks alone would miss this failure.

**Proof:** ``tests/theory/test_refine_iteration.py::test_profile_share_start``
(fraction, projected gain and simultaneous correction),
``tests/theory/test_refine_iteration.py::test_profile_share_start_code``
(coupled and independent trial blocks).

**Code:** :func:`anri.refine._iterate._fraction_step`.

**A starting lattice from recorded moments.** A badly displaced
sharp reflection can have negligible predicted light even on a
well recorded arc. An alternative initial value uses
:eq:`rf-statistic` directly. For population :math:`i` take all
its indexed crossing and recorded cell pairs in the same fixed
sensor tiles as the profile comparison. Use the indexed vector
:math:`\vec q=\matr{UBI}_i^{-1}\vec h` of each crossing and
the cell reading :math:`\vec r=\hat{\vec g}_p`. Write :math:`c`
for that cell's corrected count in :eq:`rf-statistic` and
:math:`w=c/|\vec q|^2`. Thus residuals are relative to the radius
of the reflection. The simulation here has unit monitor ratios.
One recorded cell can enter several sums. Do not assign exclusive
ownership or select maxima. Define the starting lattice to minimise
:math:`\sum w|\matr M\vec q-\vec r|^2` for that population.

.. math::
    :label: rf-profile-marks

    \begin{split}
    \matr A_i&=\sum w\vec q\vec q^T,\qquad
    \matr Y_i=\sum w\vec r\vec q^T,\qquad
    \matr M_i\matr A_i=\matr Y_i,\\
    \operatorname{rank} J&=3\sum_i\operatorname{rank}\matr A_i,\qquad
    \ker J=\{(\matr H_i)_i:\matr H_i\vec q=0
                 \text{ for every positive weight in }i\},\\
    \lambda_{\min}(\matr A_i)\|\matr M_i-\matr M_*\|_F^2
       &\le\sum w|\vec r-\matr M_*\vec q|^2 .
    \end{split}

Here :math:`J` stacks the weighted residual derivatives for all
nine entries per site. The three output rows are separate copies
of the design with rows :math:`\sqrt{w}\vec q^T`, and different
sites have separate starting variables. The normal equations make
the fitted residual orthogonal to the difference from any reference
:math:`\matr M_*`. Drop the nonnegative fitted residual sum of
squares and use the minimum eigenvalue on each row to obtain the
bound. Require three independent directions per site, positive
determinants and a resolved minimum eigenvalue after diagonal scaling.
Keep the indexed volumes. The weights and multiplicities in this
auxiliary problem do not provide a likelihood or a noise model.

**Filter (initial values only).** These readings can average
different populations along the path and inherit the effects of
censoring, parallax and binning. The bound controls a projection
of the readings, without an assertion of small physical error.
In particular, an angular error of one frame can be large relative
to the width of a sharp peak. This optional start uses the statistic
of recorded light alone. It never gives a count to a missing cell.
Report the path from the index alone alongside this test. Discard
the auxiliary normal and require the complete nonlinear score,
including censored cells, full frame integration, free volumes and
independent lattices, before reporting any reconstruction.

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_marks``
(residual derivative, rank, kernel and orthogonal projection),
``tests/theory/test_refine_profile.py::test_profile_marks_code``
(combine recorded zeroth and first moments for each crossing).

**Code:** :func:`anri.refine._profile._mark_terms`.
The starting estimator itself is checked on simulations.

**Frame-sized trial widths.** A narrow indexed spread gives little
overlap with light displaced by one frame, even when the indexed
centre is within the search interval. An alternative initialisation
uses only the scan spacing. Let :math:`h` now be the positive frame
step in radians. A uniform displacement :math:`u` in a frame has
variance :math:`h^2/12` by :eq:`rf-phase-start`. To set a numerical
scale, take three independent copies in orthogonal tangent coordinates.
For direction :math:`\vec n` of unit length, projection along any
direction has the same variance. In particular with :math:`\vec u`
the three displacements,

.. math::
    :label: rf-profile-pilot

    \operatorname{Cov}(\vec u)=\frac{h^2}{12}\matr I,\qquad
    \operatorname{Cov}(\vec u\times \vec n)
       =\frac{h^2}{12}(\matr I-\vec n\vec n^T).

The first statement uses the zero first moment and independence.
Multiplying on both sides by the cross-product matrix and its
transpose gives the second. Use a Gaussian rotation covariance
:math:`a^2 h^2\matr I/12` for a trial at factor :math:`a`, with
no added variance at zero. This matches a scale in rotation space.
It does not identify a frame with an isotropic rotation, assert a
physical distribution of the phase, or replace the frame integral.
In particular the change in omega depends on the reflection. The
calculation is a definition of starting widths. The subsequent
iterations have the full measured frame edges, separate free centres
and volumes, and the specified target spread model. Use no part of
the trial curvature in the final certificate. Check both the final
objective and the rank, since a starting choice can change which
stationary point is reached.

**Proof:** ``tests/theory/test_refine_iteration.py::test_profile_pilot``
(one-frame moments and projection).

A profile check on simulations
------------------------------

This separate check uses the generating model of :doc:`peak_shape`, in which a population
has a single Gaussian rotation distribution propagated at its central lattice by
:eq:`ps-rotation`. It tests recovery when that model is given. It cannot establish that a real
population has this shape. It leaves all populations' positions and instrument parameters at
the indexer's values. It frees an intensity :math:`V`, a central reciprocal deformation
:math:`\matr M` and a symmetric sample-frame rotation covariance :math:`\matr S` in radians
squared per population. Here :math:`\matr M` is the **central lattice of the simulator**.
It differs from the rotation average of a distribution of exact rotations. In particular
:math:`\matr S` is not :eq:`rf-central-moments`'s :math:`\matr D`. Use :eq:`rf-effective-stretch`
with the central lattice alone for this comparison. Each population is free to move independently.

**An anisotropic simulation.** In addition to fitting the existing phantoms, test
the off-diagonal entries independently of the starting widths. Use the same positions,
central lattices, intensities and scalar rotation widths :math:`\sigma_i`. Take the
matrix :math:`A` of ``test_peak_cov_rotation_code``, and let :math:`P_i` be the cyclic
coordinate permutation by the phantom's cell number modulo three. Render with

.. math::
    :label: rf-profile-tensor

    S_i=3\sigma_i^2 P_i A A^T P_i^T/\operatorname{tr}(A A^T).

**Definition:** a synthetic validation case only. The quadratic form is
:math:`3\sigma_i^2\|A^TP_i^T v\|^2/\operatorname{tr}(AA^T)\ge0`. Trace invariance
under permutations gives :math:`\operatorname{tr}(S_i)=3\sigma_i^2`. The fit receives
the original isotropic index, without the cell numbers, axes or scale of this perturbation.
The same three coordinate pairs test both diagonal and off-diagonal sensitivities by
:eq:`ps-rotation`. A null direction is still possible if the projected axes sampled along
the rays fail the joint test in :eq:`rf-profile-rank`.

**Which counts can be used after grouping?** Work on the graph of the frame with the detector's
eight-neighbour edges and independent Poisson cells. Take a fixed integer cut :math:`c` and
group size :math:`m`, with no background subtraction, saturation, cap or shared pixels. Let
:math:`B` denote the graph induced by kept pixels (:math:`N>c`), :math:`K` the recorded set
of :eq:`rec-recorded` and :math:`G_m` the union of components of size at least :math:`m`.
Use :math:`A_p=1` when, after **deleting** :math:`p`, some neighbour belongs to such a
component. Then, with :math:`D(p)` the set of neighbours,

.. math::
    :label: rf-profile-neighbour

    A_p={\bf1}\{D(p)\cap G_m(B\setminus\{p\})\ne\varnothing\}
        ={\bf1}\{D(p)\cap G_m(K\setminus\{p\})\ne\varnothing\},
    \qquad A_p\perp N_p,\qquad
    A_p=1\ \Longrightarrow\ {\bf1}_{p\in K}={\bf1}_{N_p>c}.

Every qualifying component after deletion belonged to a qualifying component before deletion.
Removing unrecorded components therefore changes none of them. The first expression uses
only other cells, the second is observable. For any recorded pixel, a qualifying component
adjacent to it after deletion has at least :math:`m` vertices reachable from that neighbour by
at most :math:`m-1` edges. This finite graph test works even when the deleted pixel was a
bridge. For an unrecorded pixel, :math:`A_p=1` precisely on :math:`\partial K` of
:eq:`rec-likelihood`.

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_neighbour`` (deletion, observability
and the recording event on every kept pattern of a two-by-three frame),
``tests/theory/test_refine_profile.py::test_profile_neighbour_code`` (including bridges, frame
and detector edges).

**Code:** :func:`anri.refine._profile._neighbours`.

For :math:`A_p=0`, whether :math:`p` *would* be recorded if kept still depends only on other
pixels. Given this event and :math:`N_p>c`, its count is a Poisson variate conditioned to exceed
the cut. Write :math:`\mu=\mu_p` for the predicted raw light, summed over all populations
**before** recording, :math:`d=c+1`, :math:`p_j=e^{-\mu}\mu^j/j!`,
:math:`q=\sum_{j=0}^c p_j` and :math:`u=1-q`. The following composite log likelihood uses
every recorded count and its measured perimeter. It avoids evaluating :math:`Z_m` by leaving
out the unobserved, unqualified cells and the selection probability of isolated positives.
Even for :math:`m=1` this sparse choice can lose information relative to a full censored fit.
It includes every recorded tail cell.

.. math::
    :label: rf-profile-score

    \begin{array}{c|c|c|c}
       &\ell_p&s_p=\partial_{\log\mu}\ell_p&w_p=-\partial_{\log\mu}s_p\\ \hline
    p\in K,\ A_p=1 & \log p_y & y-\mu & \mu\\
    p\in\partial K & \log q & -b & b(d-\mu+b)\\
    p\in K,\ A_p=0 & \log p_y-\log u &y-a&\mu+(a-\mu)(d-a)\\
    \text{otherwise} &0&0&0
    \end{array}
    \quad b=\mu p_c/q,\qquad a=\mu+\mu p_c/u.

Here :math:`\partial_\mu q=-p_c` by telescoping. For an eligible cell the two possible
score terms average to zero, since
:math:`\sum_{y>c} p_y(y-\mu)=\mu p_c`. Otherwise the conditional mean of a recorded count
is :math:`a`, so its score also averages to zero. This argument conditions on other *incident*
counts for one term at a time. It does not condition all terms simultaneously on the observed
set. The expected sum of the scores vanishes for a correct fixed experiment, even though
neighbouring terms are dependent. A selection of populations from the same observation can
introduce further dependence.

The last nonzero curvature is the variance of the conditional count. The middle one is
positive for :math:`\mu>0` since :math:`\mu-b=\operatorname E[N\mid N\le c]\le c`. Evaluate
the two tails with the indexer's :eq:`lik-censored` and :eq:`lik-saturated-series`.
For the recorded terms subtract the constant :math:`\log p_y(y)` from the log likelihood.
A conditional term can then give a negative cost. For absent light on the perimeter take the
zero limit. A trial with an unrepresentably small prediction at a recorded cell must fail
explicitly. Never add a fictitious background.

For comparing different orders of summation, account for the signed
terms. Each recorded contribution to the cost is bounded below by
:math:`\log p_y(y)\ge-y` since the appropriate probability is at
most one and :math:`y!\le y^y`. Missing contributions are
nonnegative. Thus the sum of absolute contributions to **twice**
the cost is at most twice the cost plus four times the recorded
photon count. Indeed :math:`|x|=x+2\max(0,-x)`. Splitting a cost
between visits in nonnegative fractions summing to one preserves
this bound. For fixed summands, a sum of at most :math:`n` terms
with relative rounding per addition at most :math:`u` has absolute
error at most :math:`nu/(1-nu)` times the sum of their magnitudes
when :math:`nu<1`. Expand the products of the rounding factors and
bound the terms of degree :math:`k` by :math:`(nu)^k`. If the computed sum is
:math:`C`, the photon count is :math:`Y` and the absolute error is
:math:`E`, replace the exact sum by its upper bound :math:`C+E`.
Rearranging :math:`E\le nu(C+4Y+E)/(1-nu)` gives
:math:`E\le nu(C+4Y)/(1-2nu)` for :math:`nu<1/2`.
This checks an accumulation scale only. Re-evaluating the forward calculation
can also change the summands.

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_score`` (telescoping, derivatives,
means and variance), ``tests/theory/test_refine_profile.py::test_profile_score_code`` (log
likelihood, score and curvature from independent sums).

**Code:** :func:`anri.refine._profile._terms`.

**Clipping in a simulation.** The angular and pixel cells used to
write a simulated peak can stop while its tails still carry light.
A wider search during refinement cannot recover photons that were
never generated. For one address let :math:`Y_s\ge0` be each
integrated source before the simulator's finite window and
:math:`I_s` membership of that address in the source's actual
rendered footprint, including peak selection. Hold the geometry,
exposure and populations fixed. For this comparison take the
same list of sources before clipping. Write

.. math::
    :label: rf-profile-footprint

    \begin{split}
      \lambda&=\sum_s I_s Y_s,\qquad
      \mu=\sum_s Y_s,\qquad
      \mu-\lambda=\sum_s(1-I_s)Y_s\ge0,\\
      \mathrm d\lambda&=\sum_s I_s\,\mathrm d Y_s
           \qquad\text{on an open set with constant membership},\\
      \operatorname E_\lambda[s_p(\mu)\mid A_p=1]
         &= (\lambda-\mu)u_\lambda+\lambda p_c(\lambda)
                            -q_\lambda b_\mu,\\
      \operatorname E_\lambda[s_p(\mu)\mid A_p=0,D_p=1]
         &= u_\lambda(a_\lambda-a_\mu).
    \end{split}

Here :math:`D_p` means that a kept :math:`p` would be recorded,
an event determined by the other counts. Use the zero limit of the
last row at :math:`\lambda=0`. For either event the expectation
sums over **all** outcomes of :math:`N_p`. Shifting the factorial in
the first moment above the cut gives
:math:`\lambda(u_\lambda+p_c(\lambda))`, proving the last two
lines by :eq:`rf-profile-score`. For :math:`0\le\lambda<\mu`
the first score has strictly negative expectation. The censored score
is nondecreasing in the count, with first jump
:math:`d-\mu+b_\mu=d-\operatorname E_\mu[N\mid N\le c]>0`
and subsequent jumps one. Add an independent Poisson variable of
mean :math:`\mu-\lambda` to the smaller count. The sum has mean
:math:`\mu` and Poisson law by the binomial theorem, and the score
increases with positive probability to a variable of mean zero.
The second expectation is also negative for :math:`0<\lambda<\mu`
since the derivative of :math:`a` in log mean is the strictly
positive conditional variance. Thus a systematic excess prediction
can drive a volume score down even with the true lattice. The sign
of any induced lattice error depends on its derivative. Missing
sources elsewhere can give the opposite error.

For a replay use the original :doc:`peak_shape` window dimensions,
the renderer's actual sequence of frame sizes, and the row's own
integrated frames. The largest class can be smaller than the given
frame cap. If the simulator subdivided a row into sweeps, repeat that
partition before selecting the peaks and centring their windows.
The sorted insertion index of a centre outside a sweep stops at
its edge. Cutting an already rendered row need not give the same
light. Check :eq:`ps-face-sum` separately in each sweep. The minimum
capture diagnostic in :func:`anri.simulate.stages.write_rendered_rows`
is the smallest captured share of the in-range Gaussian among
selected peaks with at least half the Gaussian in range. A maximum
absolute face loss uses neither this division nor this selection.
Both describe Gaussian fractions before applying the per-frame
intensity weights. Recompute the footprint for each proposed lattice if
testing the exact finite simulation. At a class change or a change
of origin, a term can jump by its entire light. A derivative on one
side does not certify stationarity across that change. A replay at
the true lattice is only a validation diagnostic. Never use a mask
computed from the truth for a fit. Finite simulator footprints are
not a model of exposure or censoring in an experiment.

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_footprint``
(positive lost light, differentiation, shifted moments, Poisson
addition and the score jump). The replay uses the existing forward
renderer. Window effects measured on the simulations are diagnostics.

**Replay of finite simulation windows at selected addresses.** Work
one sweep at a time, keeping indices in increasing angle order.
Here the scan is increasing with fixed translation and unit exposure,
and each tile lies entirely in one sweep. Let :math:`\mathcal W`
be the simulator's ordered frame classes, :math:`2A+1` the largest,
:math:`h` the median frame centre spacing measured from the edges,
and :math:`\sigma_\omega` the spread in degrees **before** the beam
fold, including the variance floor. Select the least available class
:math:`2a+1` reaching
:math:`2\lceil 3.5\sigma_\omega/h+1/2\rceil+1`, saturating at the
largest. This reproduces the choice in :doc:`peak_shape`. Let
:math:`(j,S,F)` be the origins from the forward renderer on the
*largest* class with a single pixel per frame. Thus :math:`j`
is the first frame and :math:`S_i,F_i` are the central pixels at
offset :math:`i`. Let :math:`s_0,f_0` be the actual detector
half widths in pixels. For a real detector address :math:`(n,s,f)`
and forward peak selection flag :math:`P`, the footprint indicator is

.. math::
    :label: rf-profile-window

    \begin{split}
       i&=n-j, \qquad j_a=j+A-a,\\
       I(n,s,f)&=P\,
         \mathbf 1_{\{|i-A|\le a\}}\,
         \mathbf 1_{\{|s-S_i|\le s_0\}}\,
         \mathbf 1_{\{|f-F_i|\le f_0\}} .
    \end{split}

Here indices outside the largest frame class give zero. To see the
identity, let :math:`c` be the left insertion index of the wrapped
folded centre into this sweep's edges, minus one. Its value may be
:math:`-1` or the sweep length. A class begins at :math:`c-a`.
For any frame common to two classes the same conditional mean of
omega is computed on its actual interval. The rounded conditional
detector centres therefore agree in both, regardless of the window
width. Enumerating consecutive detector indices about these integers
gives the last two indicators. Render the prescribed tile through
the ordinary cell integral on **that sweep** and apply the indicators.
No renormalisation by the retained fraction occurs. On a fixed open
piece differentiation follows :eq:`rf-profile-footprint`. This
reproduces finite membership for tested sources only. A source
absent from the candidate list cannot be recovered by this check.

One can retrieve the same centres without evaluating
:math:`2A+1` frames per tile. The frame of the central insertion
:math:`c=j+A` is the origin of a one-frame window on the whole
sweep. For :math:`T` consecutive frames beginning at :math:`t`,
slice their original :math:`T+1` edges and the original frame
bounds. Preserve the sweep midpoint for wrapping. If
:math:`c'` is the insertion frame in the slice, counting the
edges strictly below the wrapped centre gives
:math:`c'=\min(T,\max(-1,c-t))`, including equality at an
edge. A window of length :math:`2T+1` on this slice contains
every tile frame since :math:`0\le k<T` implies
:math:`0\le k-c'+T\le 2T`. Its frame at offset
:math:`k-c'+T` is the physical frame :math:`t+k`. Its
two detector centres are the same as those on the full sweep
by the interval argument above. Use these centres, but test
:math:`|t+k-c|\le a`, peak selection and the class on the
*whole sweep*. Using the clipped insertion for this last test
would admit light outside the actual window.

It is possible to evaluate the indicators and intensities separately.
Concatenate each sweep's **actual** frame intervals, centres and
transmissions for the fixed-tile integral. Leave the mask on each
sweep. Fixed translation makes every acquisition rate zero. Thus
each evaluation of the beam log weight and both its derivatives
uses the same position in either representation, even outside the
angular range. Inducting over the beam iterations gives the same
folded mean and covariance. Check that the selected folded centre
wraps to the same turn in both representations or fail the evaluation.
The frame integral and its conditional detector integrals then use
identical bounds and identical means. The residual beam factor uses
the same physical rotation and transmission in that frame. These
are all factors of :func:`anri.fwd.render.render_peaks`. Outside a
window the intensity and its derivatives on that piece are zero.
In particular do not replace the sweep's first or last angular
edge by an interpolated edge spanning adjacent sweeps.

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_window``
(index translations, cropped frame bounds and a common conditional mean),
``tests/theory/test_refine_profile.py::test_profile_window_code``
(exact membership including outside centres, ties and saturation).

**Code:** :func:`anri.refine._profile._window_mask`. The complete
replay is also compared to native centred windows in the rendering
software checks.

**Filter (holding a simulation footprint fixed).** A comparison
can isolate the discontinuous part of the simulator. Keep the
original address set and all its censoring and conditioning flags.
At a specified start :math:`a` estimated from the data, record the
indicator of :eq:`rf-profile-window` for every listed source and
address. Never take it from simulation truth. With :math:`Y_s(x)`
the current integrated light at one address, define its moving
and fixed-window predictions, and the light affected by changes in
membership, by

.. math::
    :label: rf-profile-anchor

    \begin{split}
       \mu(x)&=\sum_s I_s(x)Y_s(x),\qquad
       \nu_a(x)=\sum_{s:I_s(a)=1} Y_s(x),\\
       D_a(x)&=\sum_s |I_s(x)-I_s(a)|\,Y_s(x),\qquad
       |\mu(x)-\nu_a(x)|\le D_a(x),\\
       |\Phi_p(\mu)-\Phi_p(\nu_a)|
         &\le\begin{cases}
           D_a,&\text{censored},\\
           \max(|s_p(\mu)|,|s_p(\nu_a)|)\,
                   |\log\mu-\log\nu_a|,&\text{recorded, both means positive}.
           \end{cases}
    \end{split}

Here :math:`\Phi_p` is one negative log probability up to a
constant. Separate the nonnegative light added and removed by the
change. The absolute difference of those totals is bounded by
their sum. For a censored term the derivative with respect to the
mean is :math:`p_c/q\in[0,1]` by :eq:`rf-profile-score`. For a
recorded term the negative derivative with respect to log mean is
the score there, nonincreasing because its negative derivative
is either the Poisson variance or the conditional variance.
Integrate between the two log means to obtain the bound. A dark
prediction at an observed positive is a failure even if its lost
light is small. If the two indicators agree identically in an open
neighbourhood, the two costs, scores and derivatives there agree
where defined. Equality of the means at one point alone is not
enough. The derivatives of the light added and removed can differ.

Repacking with the fixed indicator keeps exactly the pairs with
:math:`I_s(a)=1`, including those with zero light at the start.
This is substitution of a binary multiplier in a finite sum. Keep
each receiver, its frame and, on shared addresses, its original
visit and divisor even if no pair survives at that receiver.
Sum the light first. The same restriction of the source list
applies to the derivative on the fixed piece. The forward
renderer still checks the current existence of a diffraction
root. Holding the window does not smooth the root equation.

This is a numerical diagnostic for these simulations only. It
removes entry and exit through moving windows, so it admits light
from outside the trial footprint and can miss light entering it.
An incorrect choice at the start can bias any of the fitted
parameters. Retain the moving-window comparison and the original
wide calculation. Report the anchor, membership and support checks,
the fixed problem's rank and decrement and the moving loss on
the same lattice. Never infer moving-window stationarity from a
fixed-window fit.

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_anchor``
(nonnegative added and removed light, censoring probability,
integrated score bound and unequal tangent at equal means).
Repacking is checked against the uncompressed source lists at
the software level.

**Scoring the archived Al simulations.** The stored rotation and strain in these
validation fixtures come from the right polar factors of
:math:`F=\mathrm{UBI}_{\rm true}^{-1}\mathrm{UBI}_{\rm ref}`. If
:math:`F=L\Lambda H^T` is its singular value decomposition, put :math:`R=LH^T`
and :math:`E_0=H(\Lambda^{-1}-I)H^T`. Using the unstrained reference of
:doc:`conventions` with :math:`B\,\mathrm{UBI}_{\rm ref}=U_0^T` gives

.. math::
    :label: rf-profile-truth

    \mathrm{UBI}_{\rm true}=\mathrm{UBI}_{\rm ref}(I+E_0)R^T,
    \qquad U_{\rm true}=RU_0,\qquad
    E_{\rm true}=\sqrt{(B\,\mathrm{UBI}_{\rm true})^T(B\,\mathrm{UBI}_{\rm true})}-I
                =R E_0 R^T.

Indeed :math:`F^{-1}=H\Lambda^{-1}L^T`. The positive square root follows by
orthogonal conjugation, since all singular values are positive. This distinction
is substantial for twins. Compare the six independent entries of the sample-frame
strain in tensor units. The rotation error is the principal rotation vector of
:math:`\widehat U(U_{\rm true} C)^T`, choosing the crystal symmetry :math:`C`
giving the smallest angle. Report the root mean square of its Euclidean length.
The reference orientation and symmetry match enter scoring only.

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_truth`` (polar factors
and sample-frame stretch). The existing lattice readout is used for validation.

**Error in the three weak combinations.** Does a good aggregate
error hide the directions identified in :eq:`lim-slice`? For a
complete simulated disk with one population per occupied site,
write :math:`A,V` for the estimated and true UBI at one site.
Take :math:`B=\beta I` as in this cubic test. Fix the proper
signed permutation :math:`C` bringing the true orientation nearest
the index, and verify that it remains nearest after refinement.
Write :math:`U,E` for the estimated sample orientation and strain,
with subscript :math:`t` for truth. Compare the **same** reciprocal
vector in both bases. For any column :math:`h` in the indexing basis,

.. math::
    :label: rf-profile-relative-map

    \begin{split}
       g_t &= V^{-1} C h,\qquad A^{-1}h=(I+Y)g_t,\\
       I+Y &= A^{-1}C^T V
            =(I+E)^{-1}U (U_t C)^T (I+E_t),\\
       (I+Y)^{-T} &= I-Y^T + (Y^T)^2(I+Y)^{-T}.
    \end{split}

Substitute :math:`h=C^T Vg_t` and use
:math:`\beta A=U^T(I+E)` from :eq:`rf-profile-truth` and
likewise for :math:`V`. The transpose inverse is the relative
real-space map by :eq:`lim-reciprocal`. Right multiplication by
:math:`I+Y^T` proves the last line. Thus a column of :math:`Y`
compares, to first order, with a **row** of the real-space error.
The diagnostic uses the exact :math:`Y` from the matrices.

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_relative_map``
(change of indexing basis, left stretch, reciprocal and real maps).
This is a validation readout of saved UBIs.

Let :math:`L` be the odd side length of the square grid of pitch
:math:`a`, with :math:`n` occupied sites and indices
:math:`j=(j_x,j_y)`. Extend the *error* by zero outside the
supplied support. Use every integer frequency
:math:`m\in\{-(L-1)/2,\ldots,(L-1)/2\}^2`, in units of
:math:`1/(La)` cycles per length. For :math:`m\ne0` take
:math:`k=(m_x,m_y,0)/|m|`, :math:`\xi=e_z\times k` and
:math:`r\in\{k,e_z,\xi\}`. Set

.. math::
    :label: rf-profile-frequency

    \begin{split}
       Z_m &= L^{-1}\sum_j e^{-2\pi i m\cdot j/L}Y_j,\qquad
       P_r(m)=\|Z_m r\|_2^2,\qquad
       R_r^2=(3n)^{-1}\sum_{m\ne0}P_r(m),\\
       \frac1{9n}\sum_j\|Y_j\|_F^2
       &=\frac{\|Z_0\|_F^2}{9n}+
           \frac{R_k^2+R_z^2+R_\xi^2}{3}.
    \end{split}

The three columns split the squared Frobenius norm by orthogonality,
including the imaginary part. In the sum of squared Fourier coefficients,
the inner sum along either grid axis is :math:`\sum_{b=0}^{L-1}z^b`
for an :math:`L`-th root of unity :math:`z`. It is :math:`L` when
the two spatial indices agree modulo :math:`L` and zero otherwise by
the geometric series. Both sums cancel the normalisation. Keep the
zero frequency separately since all nine means are seen there.
In particular :math:`R_\xi` is the weak component RMS and
:math:`\sqrt{(R_k^2+R_z^2)/2}` is its six-component counterpart.
A quarter turn of the **addresses only** sends :math:`j` to
:math:`Jj=(-j_y,j_x)`. Then :math:`Z'_{Jm}=Z_m` by equality
of phases. Since :math:`k(Jm)=\xi(m)` and
:math:`\xi(Jm)=-k(m)`, the two in-plane powers must interchange
and the vertical power stays fixed. This is a sign and axis check,
not a second experiment.

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_frequency``
(column powers, Fourier orthogonality and the quarter turn).
These energies are computed only for validation. A radial display
sums the same powers in disjoint shells and retains the corners.
No data are transformed during fitting. There is no assumption of
spatial regularity, equality of errors across grains or independence
of frequencies. The aperture and the grain boundaries affect the
spectrum. :eq:`rf-amplify` motivates the comparison for merged
light. It does not predict a universal ratio of these errors in a
finite scan with overlapping and separated signals.

**Loss of local variation.** Use pairs of distinct test sites in the same simulated
grain. Define :math:`d_{ij}=\log(U_i C_{ij} U_j^T)^\vee` with the least-angle symmetry,
and use that **same** pair of representatives in the estimates. If :math:`C_i`
minimises the individual error of :math:`\widehat U_i` relative to :math:`U_i C_i`,
compare :math:`d` to the rotation vector :math:`\hat d` of
:math:`\widehat U_i C_i^T C_{ij} C_j\widehat U_j^T`. Resolve a tie in :math:`C_{ij}`
once on the truth. A twin at a symmetry boundary can otherwise give opposite vectors
for vanishingly small errors. With individual rotation errors :math:`D_i,D_j` this
estimated product is :math:`D_i(U_i C_{ij} U_j^T)D_j^T` by cancellation.
To avoid a twin angle dominating the test of
small differences, also report pairs below the index search grid in true disorientation.
No such classification enters the fit. For either fixed set with positive denominator,

.. math::
    :label: rf-profile-contrast

    \beta=\frac{\sum d_{ij}^T\hat d_{ij}}{\sum\|d_{ij}\|^2},\qquad
    \sum\|\hat d_{ij}-a d_{ij}\|^2
       =\sum\|\hat d_{ij}-\beta d_{ij}\|^2+
         (a-\beta)^2\sum\|d_{ij}\|^2 .

This is a least-squares slope through the origin. Exact recovery gives one, replacement
by one orientation per grain gives zero. It can miss error orthogonal to the signal,
so report the residual or the individual rotation errors alongside it. The pairs are
dependent. Their number is not an independent sample size. Use exact rotations in the
product and the logarithm, without subtracting finite rotation vectors.

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_contrast`` (completion of
the square for stacked vectors). This statistic is a simulation diagnostic.

**Uncertainty of local orientation contrast.** The many pairs in a
grain are dependent. Give the slope one sensitivity to each fitted
orientation, retaining every shared frame from :eq:`rf-profile-frames`.
Hold all symmetry choices fixed. For one pair, let :math:`R` be its
estimated product above, :math:`v=\log(R)^\vee=tn` with :math:`0<t<\pi`
and :math:`\|n\|=1`. Put :math:`z=t/2`, :math:`d=d_{ij}`,
:math:`d_\parallel=nn^Td`, :math:`d_\perp=d-d_\parallel`,
:math:`D=\sum_{ij}\|d_{ij}\|^2>0`. Let :math:`u_i` be a small
**sample-frame** rotation, acting on the left. Then

.. math::
    :label: rf-profile-contrast-score

    \begin{split}
       g_{ij}&=d_\parallel+z\cot(z)d_\perp+\tfrac12 v\times d,\\
       d^T\,\mathrm dv &=g_{ij}^T(u_i-Ru_j),\\
       G_i&=D^{-1}\left(\sum_{j:(i,j)}g_{ij}-
                          \sum_{j:(j,i)}R_{ji}^Tg_{ji}\right),\\
       \widehat{\sigma}_{\beta}
         &=\left(\sum_r\left(\sum_i G_i^T z_{ir}\right)^2\right)^{1/2}
           \le\sum_i \sqrt{G_i^T\widehat C_{ii}G_i}.
    \end{split}

Here :math:`z_{ir}` is the three-component turn of population :math:`i`
induced by the **complete** score of acquisition frame :math:`r` and
:math:`\widehat C_{ii}=\sum_r z_{ir}z_{ir}^T`. At zero angle
:math:`g_{ij}=d` by continuity. Do not apply this at a logarithm cut
or while changing a symmetry choice. To derive it, differentiate
:math:`\exp([u_i]_\times)R\exp(-[u_j]_\times)` at zero and multiply on
the right by :math:`R^T`. Its axial vector is :math:`u_i-Ru_j`.
Choose coordinates with third axis :math:`n`. Differentiating Rodrigues'
formula in :eq:`ps-rotation` maps the axial component of
:math:`\mathrm dv` to itself and its transverse part by
:math:`(\sin(t) I+(1-\cos t)[n]_\times)/t`. Invert this two by two
matrix and transpose it to act on :math:`d`. The two endpoint signs
then follow by summing the numerator of :eq:`rf-profile-contrast`.
The inequality is the triangle inequality in the space of frame
scores. It gives a conservative bound on the linearised estimate
when only marginal covariances were stored. It is not a bound on
systematic error. Evaluate the slope itself from the exact products.

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_contrast_score``
(differential from the rotation matrix, endpoint terms, zero-angle
limit and frame cross terms). The slope and its plug-in uncertainty
are simulation statistics.

**Within-grain strain contrast.** A constant strain tensor within
each simulated grain cannot test recovery of local strain variation.
As a separate controlled challenge, keep every central orientation,
position, intensity and rotation covariance, but exchange the sample
strains. Let :math:`E_{d(i)}` be the true *sample* strain of a donor
site and let :math:`R_i` be the stored rotation of the receiving site.
For any assignment of donors for which :math:`I+E_{d(i)}` is positive
definite, generate the test lattices by

.. math::
    :label: rf-profile-strain-contrast

    E'_{0i}=R_i^T E_{d(i)}R_i,\qquad
    \mathrm{UBI}'_i=\mathrm{UBI}_{{\rm ref},i}(I+E'_{0i})R_i^T,\qquad
    B\,\mathrm{UBI}'_i=(R_i U_{0i})^T(I+E_{d(i)}).

The last product follows by cancellation. Its right stretch therefore
recovers the donor sample strain and the original orientation, by
:eq:`rf-profile-truth`. In the cell test, enumerate distinct pairs
of simulation grain and cell labels in lexicographic order, starting at
zero. Cycle through the first site in each grain of the original file
in increasing grain label order. An additional site test can make the
same assignment by file position instead of cell. These are imposed
contrasts for testing an inverse method, without a claim about their
physical frequency. Only the simulator and scorer see this assignment.
Start the inversion at the original unmodified index. This checks local
refinement given that start, without claiming that the altered scan
would index identically.

For distinct sites of one grain replace :math:`d_{ij}` of
:eq:`rf-profile-contrast` by the six independent entries of
:math:`E_{d(i)}-E_{d(j)}`, and :math:`\hat d_{ij}` by those of
:math:`\widehat E_i-\widehat E_j`. Also check each component separately.
Include pairs with equal strains in the error. A component with zero
total true contrast has no slope. For a group of :math:`n` sites,
expansion of the symmetric double sum gives
:math:`\sum_{i<j}(u_i-u_j)^T(v_i-v_j)=
n\sum_i u_i^Tv_i-(\sum_i u_i)^T(\sum_j v_j)`.
Thus these slopes remove one additive offset per group in the diagnostic
only. A positive offset common to a whole grain still contributes to
the absolute errors.

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_strain_contrast``
(orientation, stretch and pair sums), with :eq:`rf-profile-contrast`
for the slope. The test scans and scores are validation diagnostics.

**Uncertainty of within-grain strain contrast.** Let :math:`e_i`
and :math:`\hat e_i` list the six true and reconstructed strain
entries in sample axes. Use the same order and tensor shear as in
the error tables. For a simulated grain :math:`g` with :math:`n_g`
sites and fixed membership define :math:`c_i=n_g e_i-\sum_{j\in g}e_j`.
Let :math:`P` be the identity for the joint slope or the orthogonal
projector onto one component for its own slope. For
:math:`D=\sum_i e_i^TPc_i>0` and complete frame responses
:math:`z_{ir}` in the six strain entries, the slope :math:`\beta`
and its linearised frame variance are

.. math::
    :label: rf-profile-strain-score

    \begin{split}
       D&=\sum_g\sum_{i<j\in g}\|P(e_i-e_j)\|^2,\qquad
       w_i=\frac{Pc_i}{D},\qquad \sum_{i\in g}w_i=0,\\
       \beta&=\sum_i w_i^T\hat e_i,\qquad
       \widehat{\sigma}_{\beta}^2
             =\sum_r\left(\sum_i w_i^T z_{ir}\right)^2
             \le\left(\sum_i\sqrt{w_i^T\widehat C_{ii}w_i}\right)^2 .
    \end{split}

Collect the coefficient of each fitted strain in the pair numerator
of :eq:`rf-profile-contrast`. Either endpoint contributes the
difference of its own true strain and the other endpoint's, projected
by :math:`P^TP=P`. Summing over the other sites gives :math:`Pc_i`.
Substituting the true strains for the estimates yields the denominator.
Thus the slope is exactly linear in the fitted strains, even when
their errors are large. A common strain error in any one grain cancels
from this contrast. Use the site errors to see that error. If
:math:`D=0` omit the slope and report the pair error alone.

Apply :eq:`rf-profile-frames` with
:math:`\widehat C_{ii}=\sum_r z_{ir}z_{ir}^T`. The inner sum includes
all sites and their response to the same frame before squaring.
Expanding the square gives every cross term. The triangle inequality
in frame space gives the upper bound. Only the responses have been
linearised. This estimate is conditional on the fitted model and selected
populations. Neither the number of pairs nor the number of frames is
a replacement for the measured variance of their contributions.

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_strain_score``
(pair coefficients from both endpoints, sums for arbitrary grain size,
response to a common shift and cross terms), with
:eq:`rf-profile-contrast-score` for the frame norm inequality.
The projected slopes and their estimated variances are simulation diagnostics.

**Do immediate neighbours retain their differences?** A slope on all
pairs can hide loss at one pitch. In simulation, repeat the comparison
on a fixed subset :math:`\mathcal E` of within-grain pairs. Take each
unordered pair once. For example, on a square grid keep sites one pitch
apart along either axis. For small rotations also impose the same angle
test as in :eq:`rf-profile-contrast`. The true positions, orientations
and grain labels select these pairs **after fitting**. No difference
between sites enters the inverse problem.

For strain let :math:`P` be as in :eq:`rf-profile-strain-score`.
For any collection of strain vectors :math:`h_i`,

.. math::
    :label: rf-profile-pitch

    \begin{split}
       c_i &=\sum_{j:\{i,j\}\in\mathcal E}(e_i-e_j),\\
       \sum_i h_i^TPc_i
         &=\sum_{\{i,j\}\in\mathcal E}
           \big[P(h_i-h_j)\big]^T P(e_i-e_j).
    \end{split}

Collect the two endpoint terms of each pair and use :math:`P^TP=P`.
Taking :math:`h=e` gives the squared signal. Taking
:math:`h=\hat e` gives the numerator of the slope. A constant test
vector on each grain gives zero, so the weights sum to zero there.
This proves the same frame variance formula with these new coefficients
when the squared signal is positive. For rotations, restrict both sums
in :eq:`rf-profile-contrast-score` to the chosen pairs. For either
quantity also give the RMS error of the pair differences, including
pairs with equal truth. When the denominator vanishes only the error
has a meaning.

To see the distinction, take four sites in order along one row.
True scalar values :math:`(0,1,1,2)` and estimates :math:`(0,0,2,2)`
give a slope of one over all six pairs and zero on the three edges.
A common nonzero scale leaves both slopes unchanged. The example
therefore holds also for arbitrarily small rotations about one axis.

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_pitch``
(arbitrary edge selection, frame response and the four-site example),
with :eq:`rf-profile-strain-score` for the variance. The pair sets
are simulation diagnostics only.

**Can a scan distinguish a cell from its neighbour?** Separate
three questions. What contrast reaches the detector? Can the
reflections separate a relative rotation? What contrast did the
fit recover? For a scale estimate only, take one view, parallel
rays, square voxels of pitch :math:`a`, an untruncated Gaussian
beam of FWHM :math:`b` and a fixed angle. An offset uniformly
distributed inside a voxel projects onto the transverse unit
vector :math:`n=(n_x,n_y)`. For a sinusoidal modulation of period
:math:`\Lambda` across the beam the amplitude relative to a
point voxel and a pencil beam, before sampling, is

.. math::
    :label: rf-profile-wall-transfer

    T_\square(\Lambda,n)=
       \exp\!\left(-\frac{\pi^2 b^2}{4\log 2\,\Lambda^2}\right)
       \prod_{j=x,y}\operatorname{sinc}\!\left(\frac{\pi a n_j}{\Lambda}\right),
       \qquad \operatorname{sinc}(u)=\frac{\sin u}{u} .

The continuous value at zero is one. Integrating the harmonic
over the two uniform offsets gives the two sinc factors. The
beam contributes :eq:`lim-transfer` independently. Alternating
domains of width :math:`w` have fundamental period :math:`2w`.
For example at :math:`a=b`, :math:`w=3a`, the factors together
give 0.8650 for an axial normal and 0.8652 for a diagonal normal.
At period :math:`3a` the respective factors are 0.5568 and 0.5589,
and at the two-sample limit 0.2615 and 0.2673. Frequencies
separated by an integer multiple of the reciprocal sampling
step coincide on the transverse sample grid up to phase.
This is a view-specific transfer, not a reconstruction resolution
or a claim about the intrinsic width of a boundary. Use the
conditions on the number, direction and overlap of reflections in
:eq:`lim-mu` and the weak combinations in :doc:`limits`. The fit
retains the motion integration and actual discrete exposures.

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_wall_transfer``
(square integral, sampling identity and the two directions),
with :eq:`lim-transfer` for the normalised Gaussian.

**Checking the rendered arcs.** A rotation about the reciprocal
vector leaves its direction fixed. Other components shift a
profile as in :eq:`ps-rotation`. As a resolution check, in one
projection let two *equal* Gaussian components have the same
positive width :math:`\sigma` and centres separated by
:math:`\Delta`. In units of that width, the log of their sum
satisfies, with :math:`d=\Delta/(2\sigma)`,

.. math::
    :label: rf-profile-wall-modes

    \frac{d}{dy}\log\{e^{-(y-d)^2/2}+e^{-(y+d)^2/2}\}
        = d\tanh(dy)-y,\qquad
    (\log f)''(0)=d^2-1 .

The derivative on the right vanishes at zero and is strictly
concave on the positive half-line for :math:`d>0`. It tends to
minus infinity. By symmetry there are two modes just when
:math:`\Delta>2\sigma`. A single mode can therefore hide a
nonzero jump. The number of modes is not an estimator. Frame
integration, unequal weights, varying beam illumination and
overlapping populations need the full profiles.

**Anri's rule:** Before using a new simulated disk as a test,
inspect the integrated light in several rows and reflections at
different angles from a pole. Keep both the unthresholded
expectation and the recorded profile. Check apparent sub-peaks
against the cell labels and within-cell changes in the generator.
An artificial ladder with the period of the voxel grid must
not be counted as evidence for recovery. A piecewise constant
cell with nonzero intrinsic spread has no lattice increment per
voxel inside it. Parallax and the motion across the beam can
still change a projected profile. Show these checks separately
from the fit. Do not select or weight observations by truth.

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_wall_modes``
(derivatives and sign of the curvature of the log derivative).

**Wall recovery in a simulation.** Use horizontal and vertical
nearest neighbours with a common simulated grain and variant.
A wall edge has different cell labels at the endpoints. Every
other such edge is an interior edge. These are geometric labels.
A jump may be too small to detect. Count missing sites and their
excluded edges. Use the same positions and edges for comparing
the index and the refinement. In the following, disorientation
:math:`d_G` is the rotation angle minimised over the proper
crystal symmetry group acting on the right. With true orientations
:math:`U_i`, estimates :math:`\hat U_i`, errors
:math:`e_i=d_G(U_i,\hat U_i)` and jumps
:math:`\theta_{ij}=d_G(U_i,U_j)` and
:math:`\hat\theta_{ij}=d_G(\hat U_i,\hat U_j)`,

.. math::
    :label: rf-profile-wall-jump

    |\hat\theta_{ij}-\theta_{ij}|\le e_i+e_j,\qquad
    |\theta_{ij}-t|>e_i+e_j
    \ \Longrightarrow\
    {\bf1}_{\hat\theta_{ij}>t}={\bf1}_{\theta_{ij}>t} .

For two turns with angles :math:`a,b\in[0,\pi]` the scalar
quaternion part of the product is at least
:math:`\cos((a+b)/2)`, since the dot product of unit axes is at
most one. When :math:`a+b\le\pi` the product angle is at most
:math:`a+b`. Otherwise the bound is immediate. Common left or
right multiplication preserves the relative angle. Concatenate
minimising relative turns, transporting the middle representative
by the same symmetry. Closure of the group gives the triangle
inequality for :math:`d_G`. Apply it in each direction and then
compare the two possible sides of the threshold. This bound uses
the actual errors and is only an audit in simulation.

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_wall_jump``
(quaternion product, common symmetry and propagation of the
endpoint errors). The jump comparison is a validation statistic.

For a score such as the estimated disorientation, order the
distinct score values from low to high. Let :math:`p_k` and
:math:`q_k` count wall and interior edges at score level :math:`k`.
With totals :math:`P,Q>0`,

.. math::
    :label: rf-profile-wall-rank

    \mathrm{AUC}=
    \frac{1}{P Q}\sum_k p_k\left(\sum_{l<k}q_l+q_k/2\right).

For each wall edge count the interior edges below it and half
of those tied with it. The same area follows by traversing the
thresholds from high to low. One trapezoid has width
:math:`q_k/Q` and mean height :math:`(\sum_{l>k}p_l+p_k/2)/P`.
This is the area under the receiver operating characteristic
curve. It tests *ordering*, so even a uniformly attenuated signal
can score well. Also report the error in the sizes of the jumps,
the slope and RMS difference error in :eq:`rf-profile-pitch` on
wall edges, and apparent jumps inside cells. Give counts for
any threshold comparison. One frame width in degrees can be a
fixed reporting threshold. It is not a detection limit. Repeated
edges on one contact can be reported separately as a single
mean jump for that unordered pair of cells. No edge or cell
label is supplied to the fit. Do not infer a dislocation
density, a wall thickness or subvoxel structure from these scores.

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_wall_rank``
(ties, score levels and the area of each threshold step).
The ranks and threshold counts are validation statistics.

**A fresh scan with cellwise strain.** For a separate end-to-end
test generate the cell assignment of :eq:`rf-profile-strain-contrast`
on the entire disk. Use the same ten rings as the small controls
and run the indexer again on the resulting raw counts. The original
index does not supply the fitted positions or orientations for this
test. Check coverage independently of the indexed occupancy. A site
missed by the index is a missing result.

To budget the simulator's angular windows before rendering, take
the horizontal beam :math:`k e_x` and rotation about :math:`e_z` of
this test. Let :math:`r=|\vec g|`, :math:`t=r/(2k)` with
:math:`0<t<1`, and :math:`g_z` the axial coordinate. At a simple
crossing, for isotropic orientation spread :math:`\sigma_R`, equal
independent angular convergences :math:`\sigma_k`, and independent
relative bandwidth of standard deviation :math:`s`,

.. math::
    :label: rf-profile-aperture

    \sin^2\eta=1-\frac{g_z^2}{r^2(1-t^2)},\qquad
    \sigma_\omega^2=\frac{\sigma_R^2+\sigma_k^2+
                s^2 t^2/(1-t^2)}{\sin^2\eta}.

The Ewald condition gives :math:`g_x=-r^2/(2k)` in the
diffracting laboratory frame. Rotation preserves :math:`r,g_z`.
The square of the sine is the fraction of the transverse squared
length in :math:`y`. Use :eq:`ps-omega` and :eq:`dif-bragg`
for the second identity. The variance here is in radians squared,
before the renderer's numerical floor and beam fold. Negative
squared sine means no real crossing and zero is a tangency.

Use the renderer's existing frame class rule with angular step
:math:`h` and the standard deviation including the floor, in the same
units. The nominal odd count
:math:`2\lceil 3.5\sigma_\omega/h+1/2\rceil+1` leaves at least
:math:`3.5\sigma_\omega` between the centre and each outer edge
of centred bins if the middle frame centre is within :math:`h/2`.
Indeed the outer edge is an additional half step beyond the last
frame centre. This is a sizing calculation, **not** a bound for
a folded peak clipped at a sweep end. Check :eq:`rf-profile-footprint`
on the generated scan and retain the actual capture. No true
width or mask from the simulation is an input to the refinement.

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_aperture``
(transverse norm from the Ewald equation, angular variance and
window rounding), with :eq:`ps-omega` for the independent
derivatives. The window budget and capture are simulation checks.

**A fixed choice of sensor cells.** A predicted reflection can illuminate no recorded
pixel and no perimeter pixel. At :math:`m=1`, choose a set :math:`P` of cells from the
instrument and an independent index, including such reflections. In these cells eligibility
is automatic since every above-cut count would be recorded. Replace the first test by
:math:`A'_p=A_p\lor{\bf1}_{p\in P}`, adding each missing cell in :math:`P` once with
likelihood :math:`q`. A recorded count in :math:`P` now uses its ordinary Poisson term
even if isolated. Outside the set use the original terms. A missing count never supplies
a measurement of zero. For :math:`m>1` an unrecorded set could contain above-cut pixels,
so this replacement is forbidden.

A different use of a fixed design is to test a subset of populations in a complete
multi-grain simulation. Decide eligibility using the **whole frame before selecting
cells**, so that a bridge crossing the boundary still counts. With indexed detector
centres :math:`z_j` at the actual row, define
:math:`r_J(p)=\min_{j\in J}\|\operatorname{diag}(h)^{-1}(z_p-z_j)\|_\infty`,
in sorted omega (unwrapped onto the scan), slow and fast coordinates, with positive
half-widths :math:`h`. Empty sets have infinite distance. For a test with target
crossings :math:`T` and other crossings :math:`O` the mask and score bias obey

.. math::
    :label: rf-profile-region

    R_p={\bf1}\{r_T(p)\le1<r_O(p)\},\qquad
    |\operatorname E_{\nu_p}[R_p s_p(\mu_p)]|
       \le R_p \max(d,\mu_p)\,|\nu_p-\mu_p| .

Here :math:`\nu_p` is the actual mean and :math:`\mu_p` the modelled mean. The bound
holds for any fixed binary mask. Condition on all other counts. When eligible, crossing
the cut changes the score by :math:`d-\mu+b=d-\operatorname E[N\mid N\le c]\in[1,d]`.
When ineligible but recordable the jump has magnitude :math:`a-d` in :math:`[0,\mu]`
because :math:`\mu p_c=d p_d\le d u`. Otherwise the score is identically zero.
Above the cut its slope is at most one. Couple two Poisson counts by adding an independent
count of mean :math:`|\nu-\mu|` to the smaller mean. Telescope the jumps, take expectations
and use the zero score at :math:`\nu=\mu`. In particular any fixed subset of correct
terms still has zero mean. Neither a gap between indexed centres nor a low residual proves
that other light is absent. Check the effect of the envelope and the resulting rank.
Selecting from the fitted exposure itself can violate the fixed-design argument. Results
using that exposure are empirical tests, without the independence guarantee.

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_region`` (jumps and Poisson
coupling), ``tests/theory/test_refine_profile.py::test_profile_region_code`` (set union,
fixed eligibility, exact boundary and infinity distances).

**Code:** :func:`anri.refine._profile._panel`, :func:`anri.refine._profile._region`.

**Testing all indexed intensities together.** Hold the positions, central lattices and
spreads fixed. Let :math:`\matr P` contain the integrated light per unit volume in each
retained likelihood term. Include *every* indexed candidate, with
:math:`\vec\mu=\matr P\vec V`. Consider :math:`F=-\sum_p\ell_p` from
:eq:`rf-profile-score`. This particular conditional problem is convex. In fact, for
:math:`\mu>0` and :math:`T_d=d\int_0^1e^{\mu t}(1-t)^{d-1}\,dt`,

.. math::
    :label: rf-profile-fixed

    \begin{aligned}
    T_d&=u/p_d,\qquad
    (-\ell)''=\frac{w+s}{\mu^2}
       =\begin{cases}
           y/\mu^2 & \text{recorded},\ A=1,\\
           b(c-\mu+b)/\mu^2 & \text{perimeter},\\
           (y-d)/\mu^2+\operatorname{Var}_{T_d}(t) & \text{recorded},\ A=0,
         \end{cases}\\
    \nabla F&=-\matr P^T(s_p/\mu_p)_p,\qquad
    \ker\nabla^2 F=\ker\left(\operatorname{diag}\big(\sqrt{(-\ell_p)''}\big)\matr P\right).
    \end{aligned}

Here the variance uses the normalised integrand of :math:`T_d`. Expand the exponential,
integrating each power by parts. The coefficient of :math:`\mu^j` is
:math:`d!/(d+j)!`, the same as in :eq:`rf-profile-tail`. In the conditional case
the cost is therefore :math:`-(y-d)\log\mu+\log T_d` up to constants. Differentiating
the log integral twice gives the variance. In the perimeter case
:math:`\mu-b=\operatorname E[N\mid N\le c]\le c`. At zero light a perimeter term has
derivative one for :math:`c=0`, zero otherwise. Its second derivative
there is one for :math:`c=1`, zero otherwise, by the first nonconstant term of
:math:`-\log q` or by :math:`-\log q=\mu` for zero cut. For positive light all curvature
rows except a perimeter term at zero cut are strictly positive. To check the kernel use the
unweighted Gram matrix of exactly the positive-curvature rows and also report the scaled
spectrum of the working normal. Restrict numerical solutions to positive
predicted light on recorded cells. The rank identity follows by summing squares and tests
all intensities together. A direction represented only by unrecorded terms with
:math:`c=0` can have a nonzero slope with no curvature.

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_fixed`` (integral, gradient,
curvature, kernel), ``tests/theory/test_refine_profile.py::test_profile_fixed_code``
(coupled score, working normal and zero-light limits).

**Code:** :func:`anri.refine._profile._fixed`.

Use :eq:`rf-profile-rank`'s positive working curvature for a step, as in the joint fit.
At zero light for a missing cell with positive cut, use the right limit of
:math:`w/\mu^2=(-\ell)''+(-\ell)'/\mu`. It is two when :math:`c=1` and zero at
larger cuts, since the cost's first derivative in light is
:math:`p_c/q=O(\mu^c)`. At zero cut and zero light retain the unit slope and
use the exact zero curvature of this linear term.
Write :math:`\vec b=-\nabla F` and :math:`\matr H` for this normal. With a resolved
positive definite :math:`\matr H` solve the nonnegative quadratic of
:eq:`rf-conditional-volume` with right hand side :math:`\matr H\vec V+\vec b`.
Let its solution be :math:`\vec V+\vec p` and define
:math:`\vec y=\matr H\vec p-\vec b`. Then

.. math::
    :label: rf-profile-volume

    D=2\vec b^T\vec p-\vec p^T\matr H\vec p
     =\vec p^T\matr H\vec p+2\vec y^T\vec V\ge0,\qquad
    D=0\iff \nabla F\ge0,\quad\vec V^T\nabla F=0.

Indeed :math:`\vec y` is nonnegative and orthogonal to the target, so
:math:`\vec y^T\vec p=-\vec y^T\vec V`. Equality requires the zero step, exactly
the optimality conditions for the current volumes. They are sufficient by convexity.
Every nonzero step gives a descent direction. Use the same sufficient decrease rule
and test :math:`D` against the squared tolerance. Report the two ranks separately,
including failures. This is a fixed-candidate diagnostic using the recorded set and
perimeter. An intensity on the boundary gives no estimate of that population's deformation.
It does not change the joint estimation problem. On an independent repeat, compare
the costs of the same two fitted predictions on that repeat's **same** cells and
source list. Training improvements alone do not measure predictive benefit.

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_volume`` (quadratic, slack
and complementarity). The optimisation is an estimator, tested at software and simulation level.

**A check away from recorded groups.** The composite score uses the recorded pixels and
their perimeter. A prediction far from both contributes nothing to that score. Check such
predictions separately. Use the independent repeat simulations here. Fix a candidate lattice,
spread and position from a different exposure, and choose disjoint connected sets :math:`W`
of :math:`m` cells within frames from that prediction alone. For instance, take the central
pixel and the :math:`m-1` brightest *predicted* neighbours in the central three-by-three
square, keeping one such set per frame of a row. Do not select by measured counts. Let
:math:`a_p` be a lower bound on the candidate's predicted mean per unit intensity in the
specified cell, using its integrated frame. Light from any other source is nonnegative.

For :math:`Z_W={\bf1}\{W\subseteq K\}`, a connected set of :math:`m` kept pixels is
necessarily recorded, even at the edge of a larger group. Thus :math:`Z_W` is exactly the
indicator that *every* incident count in :math:`W` exceeds :math:`c`. In particular these
events are independent across disjoint sets even after grouping. For candidate intensity
at least :math:`V`, write :math:`u(x)=\Pr\{\operatorname{Pois}(x)>c\}`. If the measured
number of successes is :math:`s`, then

.. math::
    :label: rf-profile-visibility

    \begin{aligned}
    \nu(V)&=\sum_W\prod_{p\in W}u(Va_p)\le\operatorname E\sum_W Z_W, \\
    \log\Pr\{\textstyle\sum_W Z_W\le s\}
    &\le B(s,\nu)=
    \begin{cases}
     0 & s\ge\nu,\\
     s-\nu+s\log(\nu/s) & 0<s<\nu,\\
     -\nu & s=0<\nu .
    \end{cases}
    \end{aligned}

Indeed :math:`u'(x)=p_c(x)\ge0`. For :math:`t\ge0` bound the probability by the expectation
of :math:`\exp(t(s-\sum_W Z_W))`. Each Bernoulli factor is
:math:`1+(e^{-t}-1)\Pr(Z_W=1)\le\exp[(e^{-t}-1)\Pr(Z_W=1)]`. The resulting exponent
is :math:`ts+(e^{-t}-1)\nu`. Minimise it on the half line, taking the limit at infinity
for zero successes. At fixed :math:`V` the bound increases with :math:`s` on the lower
tail. The rejection event at level :math:`\alpha` is therefore a lower tail with
probability at most :math:`\alpha`. For :math:`k` preselected candidates, compare each
log bound to :math:`\log(\alpha/k)`. A union bound suffices even for overlapping sets
**between** candidates. Inverting the test by bisection gives a simultaneous upper
limit because :math:`B` decreases with :math:`\nu` above :math:`s`. Use the rejected
endpoint, or report no finite upper limit if it is never bracketed.

This tests a specific rendered candidate at its specified lattice and spread. Rejection
can indicate a wrong orientation, width or intensity. It is not proof of an empty voxel.
Fitting the candidate or choosing sets on the test data invalidates this guarantee.
No density is removed from the joint fit by this check.

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_visibility`` (observability,
independence, exponential bound and inversion), ``tests/theory/test_refine_profile.py::test_profile_visibility_code``
(exact Poisson sums and the three branches).

**Code:** :func:`anri.refine._profile._visibility`.

**How many counts did those groups contain?** A group can be
visible and much dimmer than the candidate predicts. Use the same
sets as in :eq:`rf-profile-visibility`. A set contributes all its
counts if all its cells exceed the cut and zero otherwise. This
statistic is observable even when a missing member causes the
small group to disappear. Assume independent Poisson cells within
and across the independent repeat simulations. Test a specified
lower bound :math:`\lambda_p=Va_p` on each of their means.
For a set in any repeat, put :math:`F_p=1-u(\lambda_p)`,
choose an order on its members and write

.. math::
    :label: rf-profile-group-count

    \begin{split}
       T_W &= Z_W\sum_{p\in W} Y_p,\qquad T=\sum_W T_W,\\
       D_W &= \sum_{j\in W} F_j \prod_{i<j}(1-F_i)
           =1-\prod_{p\in W} u(\lambda_p),\\
       L_W(r)&=D_W+
         \prod_{p\in W} e^{(r-1)\lambda_p}u(r\lambda_p),
                      \qquad 0<r\le1,\\
       \log\Pr(T\le t)
          &\le \min_{r\in\mathcal R}
              \left\{\sum_W\log L_W(r)-t\log r\right\}.
    \end{split}

Here :math:`\mathcal R` is any fixed finite set of ratios in
:math:`(0,1]` containing one. To prove the bound, first give
each count its specified lower mean. The first failing member
partitions the event :math:`Z_W=0`, on which
:math:`r^{T_W}=1`. On the other event sum the Poisson series
from :math:`c+1` at each member. Multiplying the probability of
:math:`n` by :math:`r^n` changes the mean to :math:`r\lambda_p`
and leaves the displayed exponential. Hence :math:`L_W(r)`
is the exact generating function at the lower means. Adding
independent Poisson counts of the excess means increases
:math:`T_W` weakly, so it can only decrease this expectation.
Independence of the disjoint sets now gives the product. On the
lower-tail event :math:`r^T\ge r^t`. This proves each bound
at every fixed :math:`t`. Their minimum is still a nondecreasing
upper bound on **one** lower tail, so using its value at the
observation needs no trials correction across ratios.
The finite minimum is itself a bound, with no numerical
optimisation or extrapolation required. Use the first-failure
sum in log space when the success probability rounds to one.

For a sweep with odd windows of at least three cells on every
axis, a central :math:`3\times3\times3` subwindow uses the
same frame and per-frame detector centres as the larger window.
Indeed subtracting its integer half-width and adding the central
offset cancel. Every selected member is inside the larger window
whenever its integer distance to the centre is at most one on
each axis. Check valid frames and detector addresses and use the
same folded beam, sweep selection and integrated intensities.
The value from a single selected reflection is a lower bound for
the **hypothesis** that this particular source is present at the
specified strength. Each connected set can use a different
reflection. Choose at most one set per frame and translation
for a given hypothesis. Never look at repeat counts in choosing
the locations or the candidates.

For :math:`k` preselected candidates and both bounds, compare
each log bound with :math:`\log(\alpha/(2k))`. This is the union
bound across candidates and statistics. The positions, widths,
lattices, intensities and detector calibration in this question
are held fixed. This is a one-sided test of overprediction.
Unrejected candidates need not be present. Rejection does not
identify which part of the prediction failed. No sites are
selected for refinement by this test.

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_group_count``
(tilted probabilities, first failure, coupling, lower tail and
subwindows), ``tests/theory/test_refine_profile.py::test_profile_group_count_code``
(direct finite sums and the bright tail).

**Code:** :func:`anri.refine._profile._group_transform`.

**A recorded cell with very small predicted light.** A sharp initial crossing can put a
recorded tail below the small-argument switch of the indexer's Poisson code. Retain the
gradient there. For :math:`\mu` below machine epsilon write
:math:`u=p_d T` with :math:`T=\sum_{k\ge0} t_k` as in :eq:`lik-saturated-series`.
Let :math:`z=\mu/(d+1)`, :math:`L=N-d` conditional on recording in the last nonzero row of
:eq:`rf-profile-score`. Then :math:`t_0=1`, :math:`t_1=z` and :math:`0\le t_k\le z^k`.
For :math:`0\le z\le1/8`,

.. math::
    :label: rf-profile-tail

    \begin{aligned}
    -\log(p_y/u)+\log p_y(y)&=y(\log y-1)-(y-d)\log\mu-\log(d!)+\log T,\\
    \log(1+z)&\le\log T\le-\log(1-z),\\
    z(1-z)&\le\operatorname E L\le z/(1-z)^2,\quad
    z(1-z)-z^2/(1-z)^4\le\operatorname{Var} L\le z(1+z)/(1-z)^3 .
    \end{aligned}

Sum the geometric series and its first two log derivatives, using :math:`1\le T\le1/(1-z)`
in the denominators. Each of the last three quantities differs from :math:`z` by at most
:math:`8z^2`. Replace them by :math:`z` only in the machine-epsilon regime, subtracting
the integer :math:`d` from the count first. At a positive eligible count use the log ratio
directly in the far tail. For the perimeter compute :math:`b` from the log of its factors
to avoid subtracting two nearly equal probabilities.

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_tail`` (conditional log cost and
geometric bounds), ``tests/theory/test_refine_profile.py::test_profile_tail_code`` (small means).

**Code:** :func:`anri.refine._profile._terms`.

**Joint information.** For the simulation let :math:`\vec g_{0j}` be the indexed reflection
and :math:`\vec g_j=\matr M_j\vec g_{0j}` its central scattering vector. In sensor coordinates
the centroid derivative in :math:`\vec g` is :math:`\matr H`. At a simple Ewald crossing
with an invertible detector map the measured angles and pixel invert the centroid locally.
The rotation contribution to the peak covariance follows by differentiating
:eq:`ps-rotation`. Let :math:`Y_{pj}` be the renderer's expected raw count in cell :math:`p`
from a single source :math:`j`, including the beam through the frame. Let :math:`\vec x`
collect the parameters of **all** populations.

.. math::
    :label: rf-profile-rank

    \matr\Sigma_{\rm rot}=\matr H[\vec g]_\times\matr S[\vec g]_\times^T\matr H^T,
    \qquad
    \mu_p=\sum_j Y_{pj},\qquad \vec j_p=\mu_p^{-1}\sum_j\nabla_{\vec x}Y_{pj},\qquad
    \vec b=\sum_p s_p\vec j_p,\quad
    \matr N=\sum_p w_p\vec j_p\vec j_p^T,\quad
    \ker\matr N=\bigcap_{p:w_p>0}\ker\vec j_p^T .

For an isolated population whose full spots give count, centroid and covariance, three
independent indexed reflections determine the nine central entries from the centroids.
A nonzero calibrated amplitude then determines :math:`V`. With the centre fixed, each
covariance gives the restriction of :math:`\matr S` to :math:`\vec g^\perp`. A quadratic
form vanishing on one plane has its defining linear form as a factor, by using that form
as a coordinate. Three distinct planes would require a cubic factor. Hence all six entries
are determined together. Two nonparallel reflections leave the product of their linear
forms invisible. The joint rank for three independent reflections is 16. In particular
the six covariance parameters can be measured without equating any of them.

For a concrete sufficient sampling condition take a diagonal Gaussian centred in a symmetric
three-by-three-by-three array of equal cells, with constant exposure. The ten derivatives in
amplitude, mean and covariance are cell integrals of the Gaussian times polynomials spanning
all monomials of degree at most two. In one dimension the three columns are independent:
the first moment is odd with a positive outer integral and the outer bin's conditional second
moment exceeds the central one's. Their tensor product is invertible, hence any ten of its
columns are independent. This example proves attainability in the integrated model.
Actual frame sampling, edges, grouping and superposition require testing :math:`\matr N`
itself. Identical predictions at identical positions give at least a volume exchange null.
A zero population has no centre or spread information. In the zero-spread simulator control
with :math:`\matr S` fixed to zero, test the ten remaining columns together.

By the chain rule :math:`\vec b` is the score. The sum of squares proves the kernel identity.
For the exact model the omitted Hessian terms, each proportional to a score, have zero
expectation. Solve the scaled system without dropping modes, reporting the smallest correlation
eigenvalue and the undamped :math:`\vec b^T\matr N^{-1}\vec b`. A finite decreasing line
search and :eq:`rf-secant` concern the optimisation only. Check positive volumes, proper
central deformations and admissible covariances. At an active boundary a stationary interior
estimate may not exist. Terminate with a failure if the required criterion is not met.

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_rank`` (joint derivative from
rotations, rank, two-direction null, integrated bins and overlapping columns),
``tests/theory/test_refine_profile.py::test_profile_normal_code`` (the coupled normal system).

**Code:** :func:`anri.refine._profile._normal`. The profile iteration is an estimator.
The curvature is a sensitivity, not the variance of the score. In particular the inverse of
:math:`\matr N` alone does not give error bars on the grouped fit.

**Two populations at one position.** Equal positions alone do not imply equal
spectra. Write :math:`\vec f(t)` for the vector of unit-intensity predictions in
the selected cells of one position, parametrised by the fifteen independent central
lattice and spread coordinates :math:`t`. Use the same coordinates for both entries,
transforming any differing lattice references first. When the two profiles coincide,
the differential of :math:`V_1\vec f(t_1)+V_2\vec f(t_2)` is

.. math::
    :label: rf-profile-coincident

    \delta\vec\mu=\vec f(t)(\delta V_1+\delta V_2)
              +\matr J_f(t)(V_1\delta t_1+V_2\delta t_2),\qquad
    \operatorname{rank}\matr N\le16.

Differentiate before setting :math:`t_1=t_2=t`. At positive volumes and full
single-population rank every exchange
:math:`(\delta V_1,\delta V_2)=(a,-a)` and
:math:`(\delta t_1,\delta t_2)=(V_2 u,-V_1 u)` is invisible, accounting for all
sixteen null directions. This is a linearised statement. In particular there is an
exact nonlinear ambiguity in the intensity split even with unlimited counts. With
different spectra and rows sampling the entries separately, the two full-rank
single-entry designs can instead stack to rank 32. For overlapping spots inspect the
whole measured joint matrix from :eq:`rf-profile-rank`. A positive smallest eigenvalue
by itself says nothing about precision. At unresolved separation report only what is
determined for the combined signal.

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_coincident`` (product
rule, kernel, coincident and separated joint ranks).

**Definition of the mixed simulation.** In a second check of the centred three-by-three
support, populate every indexed slot. Keep the primary simulation lattice at each site.
For each secondary use the simulated lattice at the nearest other site whose primary
index lies within the index search step of the secondary, with ties in index order.
Use that source's Gaussian spread at the new position. Split the unit volume of each
simulation site in proportion to its indexed densities. No volume sum or common spread
is imposed in the fit. This constructed positive control is separate from the original
single-population simulation. Its generating candidates are known to be present by
construction, so success does not validate automatic selection of the population count.

**Seven directions per crossing.** Differentiating the renderer in all sixteen
directions repeats work. At each linearisation take :math:`g_0=\mathrm{UBI}_0^{-1}h`,
:math:`g=M g_0\ne0` and a matrix :math:`T` whose two columns are an orthonormal
basis of :math:`g^\perp`. A source contributes through exactly the same renderer,
which uses :math:`M` only through :math:`g` and the spread through
:eq:`rf-profile-rank`. Hold :math:`T` fixed when testing differentials. Define two
linear maps from full increments to local increments, and back, by

.. math::
    :label: rf-profile-directions

    \begin{aligned}
    C(\delta V,\delta M,\delta S)&=(\delta V,\delta M g_0,T^T\delta S T),\\
    L(u,v,A)&=(u,v g_0^T/(g_0^Tg_0),T A T^T),\\
    C L&=I,\qquad
    D Y=D Y L C,\qquad \operatorname{rank} C=7.
    \end{aligned}

The first identity is immediate from orthonormality. Any vector in the kernel of
:math:`C` has zero change of :math:`g`. Its covariance change does not affect the
centroid covariance, since :math:`[g]_\times T T^T=[g]_\times`. Thus it gives zero
change in the full integrated light. Apply this to :math:`(I-LC)\delta x` to get the
second identity. In particular a lattice increment still differentiates the change
of the spread projection with :math:`g`. Only the differential of :math:`S` uses the
fixed plane restriction. Omitting spread reduces the local dimension to four.

Use the first two columns of :math:`I-2v v^T/(v^Tv)`, with
:math:`v=n+\operatorname{sign}_+(n_3)e_3`, :math:`n=g/\|g\|` and positive sign at
zero. This reflection is orthogonal and takes :math:`n` to
:math:`-\operatorname{sign}_+(n_3)e_3`, with :math:`v^Tv\ge2`. Store the two diagonal
entries of the restricted covariance followed by the single shear. In expanding a
symmetric perturbation each stored off-diagonal entry contributes to both matrix
positions. Different crossings have different maps. Expand the seven derivatives
to the original sixteen **before** combining contributions to a cell. No data
direction is removed from the joint rank test.

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_directions`` (plane,
kernel, rank, symmetric coordinates), ``tests/theory/test_refine_profile.py::test_profile_directions_code``
(both maps on oblique and axial inputs).

**Code:** :func:`anri.refine._profile._directions`.

**Computing the pixel Jacobian.** Partition the recorded set and its perimeter into disjoint
detector and frame tiles with fixed origins. Choose a list of contributing reflections from
the indexed positions in each row. The sensor integrals are :func:`anri.fwd.render.render_peaks`
at those origins, including the frame ranges and motion. For a batch, give each source its own
copy of its population parameters. Before adding light, differentiate all copies in the same
direction. If :math:`\pi(j)` is source :math:`j`'s population and :math:`\mathrm{UBI}_0`
is its full indexed UBI, then

.. math::
    :label: rf-profile-batch

    \mathrm{UBI}=\mathrm{UBI}_0\matr M^{-1},\quad
    \delta\mathrm{UBI}=-\mathrm{UBI}\,\delta\matr M\,\matr M^{-1},\quad
    \partial_{x_{kr}}\mu_p =
    \sum_{j:\pi(j)=k}\left.\frac{d}{dt}
        Y_{pj}(\vec x_{\pi(j)}+t\vec e_r)\right|_{t=0} .

Differentiate :math:`\mathrm{UBI}\,\matr M=\mathrm{UBI}_0` and use the independence of
different copies. Use the same local column number across sources and expand each result by
:eq:`rf-profile-directions` to recover these derivatives. The derivative batch has width
seven or four even when many sources contribute to a cell. The normal matrix still includes
every cross term.

The tile size only groups evaluations. The **source support** is a distinct, finite numerical
approximation. Test the envelope at the index, then check it with wider support or the full
renderer. The selected list stays fixed as the parameters move. For a nonnegative omitted
contribution :math:`\epsilon_p`, the omitted count is exactly the difference of the two
predictions. For an included mean :math:`\mu_p>0` the error in a recorded log term is at most
:math:`\epsilon_p+(y_p+d)\log(1+\epsilon_p/\mu_p)`. Indeed
:math:`a-\mu=d\,p_d/u\le d`. A perimeter term changes by at most
:math:`\epsilon_p` since :math:`b/\mu\le1`. These bounds compare nested lists at the
same parameters. They do not cover a difference in the simulator's own moving window, or
guarantee accuracy of a minimiser in a weak direction. Report any recorded cell without
predicted support.

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_batch`` (inverse, repeated
columns and term bounds). The tiled rendering and derivative use the same simulator and
are checked against separate rendering calls at software level.

**Uncertainty of the profile comparison.** Let :math:`r` identify a complete frame in its
acquisition row. Define a frame score and its linear response at fixed sensitivity, with
:math:`\matr P` the derivative of the desired output. Then

.. math::
    :label: rf-profile-frames

    \vec b_r=\sum_{p\in r}\vec j_p s_p,\qquad
    \vec z_r=\matr P\matr N^{-1}\vec b_r,\qquad
    \widehat{\matr C}=\sum_r\vec z_r\vec z_r^T,\qquad
    \operatorname E\widehat{\matr C}
       =\operatorname{Cov}\left(\sum_r\vec z_r\right)
       \quad\text{for fixed }\matr P,\matr N\text{ at the true parameters}.

The zero means follow from :eq:`rf-profile-score`. Different frames are independent in
the simulation, so all cross terms vanish. Summing inside each frame before taking an
outer product retains correlations induced by grouping, even between contributions to
different populations. For rotations and strains use :eq:`rf-readout-probes` with both
:math:`\matr D` and its perturbation zero. A perturbation of :math:`\matr S` still affects
all components through the joint inverse. Conditioning on the indexed map with independent
draws isolates this uncertainty. At the fitted parameters with the observed sensitivity the
sum is a plug-in estimate. It needs repeated draws to assess its accuracy and does not
include an unknown profile, calibration error or missing populations.

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_frames`` (independent blocks,
including within-frame dependence), ``tests/theory/test_refine_profile.py::test_profile_frames_code``
(frame scores with repeated slots and shared cells).

**Code:** :func:`anri.refine._profile._scores`. Covariances at the fitted parameters are
sample estimates.

**Which pixels produce the frame response?** After computing
eligibility on the full frame, separate its cells into two disjoint
sets :math:`A_r,B_r`. An example uses pixel centres within three
degrees of either pole and all remaining centres. Keep the same
parameters, incident light, conditional terms and joint inverse
throughout. Set :math:`L=\matr P\matr N^{-1}` as in :eq:`rf-profile-frames`,
or :math:`L=\matr P\matr K^{-1}` in the resolved observed-curvature diagnostic
of :eq:`rf-profile-influence`. Sum **all** the sources of a shared
pixel before evaluating its score. Put

.. math::
    :label: rf-profile-frame-parts

    \begin{split}
      a_r &= L\sum_{p\in A_r} j_p s_p,\qquad
      d_r = L\sum_{p\in B_r} j_p s_p,\qquad z_r=a_r+d_r,\\
      C_A &= \sum_r a_ra_r^T,\quad
      C_B = \sum_r d_rd_r^T,\quad
      X = \sum_r(a_rd_r^T+d_ra_r^T),\qquad
      \widehat C=C_A+C_B+X,\\
      |u^T X u| &\le 2\sqrt{(u^T C_A u)(u^T C_B u)} .
    \end{split}

Linearity of the fixed solve gives the first line. Expand the
outer product of its sum, then apply Cauchy--Schwarz to the two
lists of scalar projections along :math:`u`. In particular the
mixed term is signed. Equal and opposite responses give zero total
despite two nonzero squares. The same calculation with a stacked
list of projections bounds a sum over several readouts. With a common divisor and
RMS magnitudes denoted by :math:`s,s_A,s_B`, division by that
divisor and taking square roots gives
:math:`|s-s_B|\le s_A\le s+s_B`. A hypothesis that the outer
region alone has the size of the actual error therefore predicts
a minimum inner-region response whenever the total exceeds that error.
Disjoint cells of one frame can have dependent contributions.
Attributing a large square to a set of addresses describes sensitivity
to the recorded frame scores. It does not identify a cause of
model error or predict the result of refitting with one set omitted.

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_frame_parts``
(counts with a shared address, fixed joint solve, signed cancellation
and a sum of squares),
``tests/theory/test_refine_profile.py::test_profile_frame_parts_code``
(frame outer products from separate cells).

**Code:** :func:`anri.refine._profile._frame_parts`.
Accumulation in the simulation is a sample diagnostic.

**Independent noise checks.** To assess :eq:`rf-profile-frames` on
a simulation, fix the indexed starting map, geometry, expected counts
and fitting procedure. Draw independent Poisson counts. Apply the
threshold and grouping again on every draw, retaining the complete
frame during segmentation. The sets of recorded and perimeter cells
may change. Check convergence, rank, population order and boundary
status on every draw. If a fit fails or reaches a boundary, report it.
Do not present a selected set of surviving fits as unconditional evidence.

For each draw, stack the errors in a vector :math:`e`. Take the
sample-frame rotation vectors on the same symmetry branch in radians,
or the six independent strain errors at each site. For :math:`n`
sites, put :math:`c=n` for rotations and :math:`c=6n` for strain.
Let :math:`V` be the sum of the corresponding diagonal entries of the
estimated output covariance divided by :math:`c`. This comparison
uses the trace, so it only needs the marginal blocks. Within each
of :math:`K\ge2` disjoint pairs of draws with a common distribution
use the two errors :math:`e_1,e_2` and the estimates :math:`V_1,V_2`.
For finite second moments,

.. math::
    :label: rf-profile-draw-check

    \begin{split}
       S&=\frac{\|e_1-e_2\|^2}{2c},\quad
       A=\frac{e_1^T e_2}{c},\quad
       D=S-\tfrac12(V_1+V_2),\\
       S+A&=\frac{\|e_1\|^2+\|e_2\|^2}{2c},\qquad
       \operatorname E S=\frac{\operatorname{tr}\operatorname{Cov}(e)}{c},
       \quad \operatorname E A=\frac{\|\operatorname E e\|^2}{c},\\
       \bar D&=K^{-1}\sum_{p=1}^K D_p,\qquad
       \operatorname E\frac{\sum_p(D_p-\bar D)^2}{K(K-1)}
            =\operatorname{Var}(\bar D).
    \end{split}

The last identity additionally requires finite variance of :math:`D`.
Expand each squared norm component by component. Independence of the
draws makes each cross product's expectation the squared mean.
For the last line the centred sum is
:math:`\sum_p D_p^2-K\bar D^2`. In the expansion of the mean square,
there are :math:`K` diagonal terms and :math:`K(K-1)` independent
cross products. The same variance identity holds for :math:`A`.
A common bias cancels from :math:`S` and still contributes to the
mean squared error. The finite estimate of squared bias can be
negative. Report its sign. A calibrated trace predicts zero mean
:math:`D`. A nonzero mean can arise through the fitted weights,
linearisation, support or a misspecified light model. The number of
independent units in this check counts pairs of noise draws, regardless
of the number of sites or measurements. This experiment leaves out
variation of the index and instrument.

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_draw_check``
(independent moments, cross products, signed bias and sampling variance
for arbitrary pair count). The repeated fits are validation statistics.

**Does the magnitude of the error agree in correlated directions?**
For a simulation, compare each site's measured readout error
:math:`e` with a reported covariance :math:`C`. Use the same sample
axes for both. Take either the three components of the rotation
logarithm, the six sample strains or both, in that order. The
rotation error is finite, whereas the estimated response is a
tangent at the fit. Use radians throughout this calculation.
A trace can agree even when a linear combination is poorly predicted.

For an error of dimension :math:`p` with finite second moments,
mean :math:`b` and actual covariance :math:`\Sigma`, take a fixed
symmetric matrix :math:`A`. For a fixed positive definite
:math:`C` put :math:`D_{ii}=\sqrt{C_{ii}}` and factor
:math:`D^{-1} C D^{-1}=LL^T`, with :math:`L` lower triangular
and :math:`D` diagonal. Then

.. math::
    :label: rf-profile-scale-check

    \begin{split}
        \operatorname E[e^TAe]&=\operatorname{tr}(A\Sigma)+b^TAb,\\
        q&=\|L^{-1}D^{-1}e\|^2/p=e^TC^{-1}e/p,\\
        C=\Sigma\quad &\Longrightarrow\quad
            \operatorname E[q]=1+b^TC^{-1}b/p.
    \end{split}

Expand the quadratic and use
:math:`\operatorname E[e_i e_j]=\Sigma_{ij}+b_i b_j`.
The second line follows by inverting :math:`C=DLL^TD`, and
:math:`\operatorname{tr}(C^{-1}C)=p` gives the third. For
:math:`A=I` the first line gives the trace check. These identities
apply to averages of the corresponding expressions over fixed sites
by linearity, even if the estimates are correlated along a ray.

Report the minimum eigenvalue of the correlation matrix at each
site. If its positivity is numerically unresolved, flag that
site and withhold the corresponding aggregate of :math:`q`. Do
not drop directions. In a fitted map :math:`C` is itself estimated
from the same data. The fixed-matrix expectation above gives a
reference, with no claim of an exact mean, a chi-squared law or a
confidence level. Groups formed by ranking a fitted uncertainty
are descriptive. For repeated independent draws also report
:eq:`rf-profile-draw-check`.

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_scale_check``
(expansion, correlated errors, and the scaled solve).
Comparing to known truth is a validation statistic.

**Splitting the calculation.** Partition the cells of each row by whole tiles. A block
contains every selected contributor to each of its cells. It need not contain an entire
frame. For block :math:`B` let :math:`\matr J_B` be the log-light Jacobian with contributions
from one population **summed before squaring**, and :math:`\matr D_{rB}` the diagonal selector
for the cells of frame :math:`r` in that block. Then

.. math::
    :label: rf-profile-blocks

    \matr N=\sum_B\matr J_B^T\operatorname{diag}(\vec w_B)\matr J_B,\qquad
    \vec b=\sum_B\matr J_B^T\vec s_B,\qquad
    \vec b_r=\sum_B\matr J_B^T\matr D_{rB}\vec s_B.

Expand the products by cell. Each term appears exactly once. Splitting a cell between two
blocks before the product would omit both cross terms. Accumulate a frame's entire vector
before its outer product in :eq:`rf-profile-frames`, even if it spans blocks.
Unoccupied padding contributes zero. Equivalently, append zero rows to
:math:`\matr J_B` and extend the diagonal weights by zeros. A product batch
entirely in this suffix may be skipped. With :math:`m` occupied rows and
:math:`w` rows per batch the last included batch ends at
:math:`w\lceil m/w\rceil`, which lies between :math:`m` and :math:`m+w-1`.
Changing :math:`w` can change floating point summation order. The normal
matrix and its eigensystem are still dense in the total number of parameters. This partition bounds the resident derivatives for small
validation maps. It does not remove that dense limit.

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_blocks`` (partition, cross
terms and frame sums). The block schedule is checked at software level.

**Within a product.** Consider any disjoint subpartition of the cells
in :eq:`rf-profile-blocks`. In part :math:`T` let :math:`A_T` contain
all populations appearing in its source lists. Let :math:`\matr P_T`
select all coordinates of those populations, in any common order.
Writing :math:`\matr G_T=\matr J_T\matr P_T^T`, the missing columns are
identically zero, so :math:`\matr G_T\matr P_T=\matr J_T`. For every
step :math:`\vec v` the directional derivatives are therefore identical.
In particular,

.. math::
    :label: rf-profile-columns

    \matr N=\sum_T\matr P_T^T\left(\matr G_T^T\operatorname{diag}
           (\vec w_T)\matr G_T\right)\matr P_T,\qquad
    \vec b=\sum_T\matr P_T^T\left(\matr G_T^T\vec s_T\right).

Substitute the factored Jacobian in :eq:`rf-profile-blocks`.
Any additional zero columns and zero rows of the selector leave
the identity unchanged. This test of structural support uses **no**
threshold on values, derivatives, intensities or distances beyond the
original model support. All contributing populations still enter all
cross terms. With :math:`p` parameters per population and :math:`n`
populations, a dense product on :math:`t` cells costs
:math:`2t(pn)^2` multiply and add operations (counting an accumulation
from zero). A local product replaces :math:`n` by the padded number
:math:`k_T\ge|A_T|`. It also needs up to :math:`(p k_T)^2` additions
at specified global addresses. This saves dense arithmetic only
where :math:`k_T<n`. It does not reduce the final matrix dimension.

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_columns``
(joint light, arbitrary local column order, padding and cross terms),
``tests/theory/test_refine_profile.py::test_profile_normal_code`` (full
columns and non-contiguous local groups with a repeated source).

**Code:** :func:`anri.refine._profile._normal`. The column schedule
uses distinct, unused population numbers for any padding so that
the scatter index is injective. Its ordering is a software check.

A larger batch changes the number of consecutive tiles handled at
once. It may also merge consecutive groups of rows in this product.
Apply the same identity to the union of their active columns. Padding
uses zero weights and no additional terms enter the objective.
For a rendering batch of at least 32,768 tiles the implementation
allows four times as many rows and four times the storage per local
Jacobian. With at most sixteen columns per population this raises
the target buffer limit from 32 to 128 MiB at double precision.
A single row is the minimum allocation. Neither limit includes the
square normal, the renderer or temporary arrays. Large batches can
also increase the number of unused columns and operations. Check
actual memory and timing on the intended device.

**Curvature of the recorded profiles.** A positive sensitivity
certifies first-order identifiability on the chosen support.
It does not certify a local minimum of the realised objective.
In particular, clipping can leave large residuals even at the
true lattice. Keep the same data, physical parameters and score.
On a smooth interior branch write :math:`\Phi=-\sum_p\ell_p`,
:math:`\mu_p=\sum_j Y_{pj}`, where a source :math:`j` belongs to
one population :math:`i(j)`, and
:math:`J_p=\partial_{\vec x}\log\mu_p` (a row).
For positive light the chain rule gives the **observed** Hessian

.. math::
    :label: rf-profile-observed

    \begin{split}
      \matr K=\nabla^2\Phi
         &=\matr J^T\operatorname{diag}(\vec w+\vec s)\matr J
             +\operatorname{blockdiag}_i\,\matr B_i,\\
      \matr B_i&=\sum_{j:i(j)=i} C_j^T
           \left.\nabla^2_{\vec z}
           \left[-\sum_p\frac{s_p}{\mu_p}
                  Y_{pj}(\vec x_i+L_j\vec z)\right]
           \right|_{\vec z=0} C_j .
    \end{split}

Here :math:`s_p` and :math:`\mu_p` inside the square brackets are
**held fixed** at the evaluation point. Differentiate
:math:`-\ell_p(\log\mu_p)` twice. The first term is from
:eq:`rf-profile-fixed`. The second derivative of the sum of the
sources contains no mixed population derivatives. The first
term still contains every cross term. Zero-light cells with
identically absent signal contribute zero on a smooth branch.
For the positive cuts here a missing count also has zero
first derivative in light at zero. Never accept a dark prediction
at a recorded count.

For the sharp comparison :math:`C_j,L_j` are the four-coordinate
maps in :eq:`rf-profile-directions`. In this case the light depends
on :math:`V` and :math:`M g_0`, a **linear** projection. In a
neighbourhood of the evaluation point,
:math:`Y(\vec x+\vec h)=Y(\vec x+LC\vec h)`, so differentiating
twice proves the contraction above. For free spread retain **all
six** spread increments in both maps, for ten local coordinates.
The seven-coordinate first derivative cannot simply be differentiated
with its transverse basis frozen. A lattice change rotates that
plane. For instance, for :math:`g=e_1+t e_2` and
:math:`S=u(e_1 e_2^T+e_2 e_1^T)`, the third diagonal entry of
:math:`[g]_\times S[g]_\times^T` is :math:`-2tu`, invisible
to a spread-only perturbation at the origin but with a nonzero
mixed derivative. This example is a differential and can be added
to a positive isotropic covariance. Within a batch the same
local increment may be applied to every source copy before
summing by population, since each output depends only on its
own copy.

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_observed``
(direct Hessian of a mixed measurement, repeated population,
projection and missing mixed derivative),
``tests/theory/test_refine_profile.py::test_profile_observed_code``
(contracted source curvature, copies and padding), with
``tests/theory/test_refine_profile.py::test_profile_normal_code``
for the weighted joint product.

**Code:** :func:`anri.refine._profile._source_curvature`,
:func:`anri.refine._profile._curvature_block`,
:func:`anri.refine._profile._add_curvature` and
:func:`anri.refine._profile._evaluate` with the observed option.
The Hessian evaluation is a diagnostic. Check that the selected
crossings are regular and keep the spectrum even when negative.
At a stationary point on a twice continuously differentiable
branch, positive definiteness is sufficient for a strict local
minimum by Taylor expansion. A numerical small score or the
curvature on one branch alone does not establish such a minimum.

**How much of a large response comes from the working normal?**
In :eq:`rf-profile-frames` the same weakly measured directions can
amplify random noise and systematic residuals. Use an interior fit
with positive definite joint normal :math:`N`. Keep every fitted
unknown. Write :math:`N=DLL^TD` with a positive diagonal scale
:math:`D` and lower triangular :math:`L`. Let :math:`P` be one
site's readout derivative and :math:`b_r` the score for an
acquisition frame, with all parameters in the same order. Compare
the matrix :math:`U` of the local unit ellipsoid and the whole-frame
estimate :math:`C_F` by

.. math::
    :label: rf-profile-ellipsoid

    \begin{split}
        U&=P N^{-1} P^T,\qquad
        \max_{d^TNd\le1} a^TPd=\sqrt{a^T U a},\\
        U&=P_I D_I^{-1}\big[(LL^T)^{-1}\big]_{II}
                 D_I^{-1}P_I^T,\qquad P_{I^c}=0,\\
        C_F-U&=P N^{-1}
                  \left(\sum_r b_r b_r^T-N\right) N^{-1}P^T.
    \end{split}

Put :math:`y=L^TDd`. The constraint is the unit ball and the
coefficient of :math:`y` is :math:`L^{-1}D^{-1}P^Ta`.
Cauchy--Schwarz gives the maximum, attained in the coefficient's
direction, or by zero when it vanishes. Inverting the factors
and restricting to the readout's columns :math:`I` gives the
second line. Invert the **whole** matrix before taking the site
block. Inverting the principal block first would hold all other
sites fixed. Subtract the first line from :eq:`rf-profile-frames`
to get the third line.

This separates a large unit response from additional changes due
to the observed score products. At fixed matrices the two agree
in expectation if the expected sum of score products equals
:math:`N`. Connected recording, a misspecified light model, reuse
of fitted residuals or data-dependent support can break this
condition. Keep the two diagnostics separate. The ellipsoid describes
the working quadratic and gives no independent uncertainty guarantee.

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_ellipsoid``
(coupled sites, a local readout with nuisance parameters, scaled
inverse, attaining displacement and frame products). The comparison
is a fixed-fit validation diagnostic.

**Response to changing a frame's weight.** The working normal and
the observed Hessian can yield very different sensitivities at the
same fitted parameters. The latter is also a test of curvature in
the joint problem. Let :math:`\Phi=\sum_r\phi_r` sum losses over
**whole** frames and :math:`b_r=-\nabla\phi_r(x_0)`. At an interior
point :math:`x_0` on a twice continuously differentiable branch
suppose :math:`K=\nabla^2\Phi(x_0)` is positive definite. To
differentiate at the saved point even with a small residual score,
hold that score fixed in a linear correction for this calculation
alone. Let :math:`P` be the derivative of the lattice readout there.
For a vector of small changes :math:`t` in the frame weights,

.. math::
    :label: rf-profile-influence

    \begin{split}
       \Phi_t(x)&=\sum_r(1+t_r)\phi_r(x)-
                           (x-x_0)^T\nabla\Phi(x_0),\\
       \nabla\Phi_t(x(t))&=0,\qquad x(0)=x_0,\qquad
       \left.\partial_{t_r} x(t)\right|_0=K^{-1}b_r,\\
       C_K&=\sum_r (P K^{-1} b_r)(P K^{-1} b_r)^T .
    \end{split}

Substitution shows stationarity at zero and the derivative in
:math:`x` of the gradient is :math:`K`. It is invertible, so the
implicit function theorem gives a local stationary branch.
Differentiating its equation gives :math:`K\partial_{t_r}x=b_r`.
The last line is the covariance of the linear readout response to
weight perturbations with identity covariance, by matrix
multiplication. At exact stationarity the linear correction is zero.
The fitting objective is unchanged. For example, in one coordinate
with :math:`K=\kappa N` the squared response is multiplied by
:math:`1/\kappa^2` relative to :eq:`rf-profile-frames`. A
nonzero curvature change alone does not determine the sign of a
change in an arbitrary multi-parameter readout.

In a joint disk use the same common address order as in
:eq:`rf-profile-full-frame`. The factors for the first term of
:eq:`rf-profile-observed` are the derivatives of log light
weighted by :math:`\sqrt{w_p+s_p}` since :math:`w_p+s_p=
\mu_p^2\partial_{\mu_p}^2(-\ell_p)\ge0` at positive light
by :eq:`rf-profile-fixed`. Keep the second derivative of **each**
source in its population block, including sources at shared addresses.
Use the total light for both terms and keep all off-diagonal products.
To compare spectra, scale by :math:`D_{ii}=\sqrt{N_{ii}}` from
the working normal even if :math:`K` is indefinite. The scaled
matrix :math:`D^{-1}KD^{-1}` has the same inertia because its
quadratic form at :math:`v` is that of :math:`K` at
:math:`D^{-1}v`, a bijective change of variables. Its trace is
:math:`\sum_i K_{ii}/N_{ii}`, which need not equal the number
of parameters. The same triangular solves apply if the assembled matrix is positive
definite. Check the diagonal, pivots, scaled spectrum and recording
support. A failure is an unresolved curvature check and must not be
repaired by removing eigenvectors. Report the working sensitivity
rank and decrement separately. Neither covariance need estimate the
actual errors on a particular scan. The score derivative does not
include discrete changes of branch, footprint or index.

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_influence``
(frame derivative, common light, two orders of curvature and
weight covariance), with :eq:`rf-profile-observed` for the source
contraction and :eq:`rf-profile-panels` for the solves.
This is a fixed-state validation diagnostic.

**A step using the observed curvature.** At an interior anchor
with resolved sensitivity :math:`N=DU\Lambda U^TD` define

.. math::
    :label: rf-profile-observed-step

    \begin{split}
        A &= D^{-1}U\Lambda^{-1/2},\qquad
        A^T K A = W\operatorname{diag}(\kappa_i)W^T,\\
        r_i &=\begin{cases}
           \kappa_i & \text{if the observed matrix is positive and resolved},\\
           1+|\kappa_i-1| & \text{otherwise},
        \end{cases}\\
        P &= AW\operatorname{diag}(1/r_i) W^TA^T .
    \end{split}

The eigenvectors are orthonormal. Use the same relative
rank criterion on the observed ratios as in :eq:`rf-joint-rank`.
Since :math:`A^T N A=I`, a generalised eigenvector :math:`v_i=AW_i`
has :math:`v_i^T K v_i=\kappa_i` for unit sensitivity.
For a locally quadratic objective, along this direction the
sensitivity step of length one passes the sufficient decrease
test in :eq:`rf-secant` only for :math:`\kappa_i\le3/2`.
Indeed the predicted decrease for a score :math:`b=Nv_i` is
:math:`1-\kappa_i/2` and the test requires at least :math:`1/4`.
In the resolved case :math:`P=K^{-1}`. Otherwise each
:math:`r_i\ge1` and :math:`r_i\ge\kappa_i`. Thus for every nonzero
score :math:`b` the step :math:`p=Pb` has :math:`b^Tp>0` and
:math:`p^TKp\le b^Tp` at the anchor. Its predicted decrease
there is at least :math:`b^Tp/2`. No direction is removed.

Reusing this positive inverse at other points, in
:eq:`rf-secant` or as one diagonal block in
:eq:`rf-profile-precondition`, still gives a descent direction
before the feasibility and actual decrease tests. Only the
direction is changed. The actual decrease test is essential away
from the anchor. Keep the original data sensitivity, rank test,
stopping bound and frame uncertainty. This preconditioner does
not change which measurements enter, which parameters are free
or what is reported at convergence.

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_observed_step``
(change of coordinates, descent, quadratic decrease and inverse),
``tests/theory/test_refine_profile.py::test_profile_observed_step_code``
(positive and indefinite observed curvature).

**Code:** :func:`anri.refine._profile._curvature_inverse`.

**Curvature on a subset of cells.** A proposal can use exact
second derivatives on a fixed set :math:`R`, such as the cells
within the angular search for tangencies in
:eq:`rf-profile-pole`. Call its complement :math:`F`. For a
displacement :math:`p` about an interior anchor :math:`x`, use
the actual likelihood on :math:`R` and linearise the log light
on :math:`F`. Write :math:`\Phi_j=-\ell_j` for the loss as a
function of log light at one address. The trial model and its
derivatives at zero are

.. math::
    :label: rf-profile-partial-curvature

    \begin{split}
       m(p)&=\Phi_R(x+p)+\sum_{j\in F}
          \Phi_j\big(\log\mu_j(x)+J_jp\big),\\
       -\nabla m(0)&=b,\qquad
       \widetilde K=\nabla^2m(0)=N+(K_R-N_R),\\
       K-\widetilde K&=-\sum_{j\in F}s_j\,\nabla^2\log\mu_j,\qquad
       |p^T(K-\widetilde K)p|\le
           \|p\|^2\sum_{j\in F}|s_j|\,\|\nabla^2\log\mu_j\|_2.
    \end{split}

Here :math:`\Phi_R` denotes the sum of the actual losses on :math:`R`.
The first derivative of the linearised log light at zero is exact.
Its second derivative vanishes, leaving only the weighted square.
Subtracting the two Hessians and applying the spectral norm bound
term by term proves the last line. As in :eq:`rf-profile-observed`,
omit identically absent light with no record on a regular branch.
The correction is additive over cells only after summing all
contributors to each address. With a different source list the
identity for :math:`K-\widetilde K` need not hold.

The error bound need not be small. The positive inverse construction
in :eq:`rf-profile-observed-step` applies to any symmetric trial
matrix, including one assembled with approximate source lists.
Its quadratic decrease then refers only to the trial matrix. A
nonzero score has a strict descent direction under this inverse.
Keep the full objective decrease test, rank and stopping criterion.
This does not require the selected cells to have full rank in
isolation. Report the selection and distinguish this spectrum from
the observed one.

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_partial_curvature``
(mixed log light with an arbitrary readout likelihood, derivative,
curvature difference and directional bound), with
``tests/theory/test_refine_profile.py::test_profile_observed_step``
for positivity.

**Keeping only one row of frame scores.** At an interior solution with resolved
joint rank, retain the final factors
:math:`\matr N=\matr D\matr U\matr\Lambda\matr U^T\matr D` of :eq:`rf-joint-rank`.
Here :math:`\matr D` is the positive diagonal column scaling. Form a matrix :math:`\matr B_i`
of complete frame scores as columns for row :math:`i`. A row is a partition of frames,
including all their tile contributions, not a grouping of neighbouring populations. For
the output of site :math:`k` let :math:`\matr P_k` include the selection of that site's
parameters. Then

.. math::
    :label: rf-profile-row

    \matr X_i=\matr D^{-1}\matr U\matr\Lambda^{-1}
                  \matr U^T\matr D^{-1}\matr B_i,\qquad
    \widehat{\matr C}_{kk}=\sum_i(\matr P_k\matr X_i)(\matr P_k\matr X_i)^T.

Multiplication by :math:`\matr N` gives :math:`\matr B_i`. Horizontal concatenation
of the solution blocks times its transpose is the sum of their products. Thus
:eq:`rf-profile-frames` can discard a row **after** applying the full joint inverse and
accumulating the products. This retains the effect of every other population without
forming a covariance between all pairs of sites. Zero columns for padding have zero
response. With :math:`p` free parameters and at most :math:`f` active frames in a row,
one score buffer now needs :math:`pf` scalars, up to rounding the frame count to the next
power of two. The fit itself still uses a dense :math:`p\times p` matrix.

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_row`` (partition and inverse),
``tests/theory/test_refine_profile.py::test_profile_row_code`` (mixed sites and the central
lattice readout).

**Code:** :func:`anri.refine._profile._uncertainty`.

**Starting a sharp comparison.** On simulations with a specified zero intrinsic
width, test the ten-parameter model separately from the free-spread model. A sharp
start can assign negligible light to an observed cell displaced by the index
error. Give the *initial* rendering a fixed rotation covariance
:math:`\eta^2 S_{0i}` per site, where :math:`S_{0i}` is the indexed covariance,
and reduce :math:`\eta` to zero. At each stage fit just the volumes and central
lattices. Write :math:`E` for the insertion of these ten directions per site
into the sixteen and :math:`d_\eta` for the fixed covariances in the other slots.
At :math:`x=Ez+d_\eta` the conditional system is

.. math::
    :label: rf-profile-conditional

    J_z=J_xE,\qquad b_z=E^T b_x,\qquad N_z=E^TN_xE,\qquad
    \ker N_z=\{v:Ev\in\ker N_x\}.

Apply the chain rule, then :eq:`rf-profile-rank`. The null-space claim follows
by writing the quadratic as a squared norm with the nonnegative weights.
At a fixed covariance only the intensity and the three coordinates of the
reflection vector are needed in :eq:`rf-profile-directions`. Report every
start and its factor. Intermediate passes supply initial values only. Use
the exact same measured cells, frame integration and masks for the sharp
fit at :math:`\eta=0`, require the undamped stopping test and quote
uncertainties conditional on zero width. The free-spread test may start at
this fit and releases *all* six entries on the positive semidefinite cone
per site. Check its own rank and constrained decrement. Neither agreement
nor convergence at zero width establishes that width on unknown data.

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_conditional``
(affine restriction and weighted Gram factors). The restricted fit is an
estimator checked on simulations.

**A full simulated disk.** For the one-population-per-site *validation*
use the circular support of the simulation and retain the largest indexed
density at each site. This fixes a list for a controlled recovery test only.
Check the site set explicitly, report the other candidates, and keep a separate
multiple-population test. Neither a low intensity nor being a second entry
establishes absence. The truth values of orientation, strain, density, spread,
population labels and grain boundaries do not enter the fit.

For the single-phase cubic example, form connected components of a graph of
indexed orientations. An edge joins *any* two with disorientation smaller
than the coarse angular search spacing, regardless of spatial position.
With unit quaternions, minimising Euclidean distance over both signs and the
right crystal group gives :math:`2\sin(\theta/4)` at disorientation
:math:`\theta\in[0,\pi]`. Indeed the largest absolute scalar product is
:math:`\cos(\theta/2)`. Edges decide which detector terms to compute together.
They impose no relations on any fitted quantities. A chain may have endpoints
many search steps apart.

For each component :math:`j` let :math:`I_{pj}` indicate whether cell :math:`p`
is covered by one or more of that component's indexed envelopes of
:eq:`rf-profile-region`. Define :math:`R_{pj}=I_{pj}\prod_{i\ne j}(1-I_{pi})`.
Use a *common* envelope rule and determine conditional eligibility on the whole
measured frame. Model each retained term using the source list of its component.
Then for this specified finite model

.. math::
    :label: rf-profile-disk

    R_{pi} R_{pj}=0\ (i\ne j),\qquad
    \Phi(\vec x)=\sum_j\Phi_j(\vec x_j),\qquad
    \matr N=\bigoplus_j\matr N_j,\qquad
    \lambda_{\min}(\matr C)=\min_j\lambda_{\min}(\matr C_j),\qquad
    D_*=\sum_j D_{*,j}.

Here :math:`\matr C` is the diagonally normalised sensitivity, and
:math:`D_*` the maximum twice-gain on the product of the feasible sets.
The product of two masks contains :math:`I_{pi}(1-I_{pi})`. Each surviving
term depends on one block only. Thus all mixed partials between blocks vanish,
normalisation is blockwise and the characteristic polynomial factors.
Maximising the sum over independent feasible steps separates the gain too.
Sum upper certificates :math:`U_j` of :eq:`rf-profile-work`, reporting both
the component tests and the whole-map bound. For a common total tolerance
:math:`\tau` use :math:`\tau/\sqrt{J}` per component when testing
:math:`J` components. A local fit may be inspected before all other fits finish,
but a full-map claim requires all blocks. The score covariance may still have
cross terms because the grouping events of different components on the same
frame can be dependent. For an individual population the diagonal block of
the frame sandwich still uses only its own component's frame scores.

**Filter (disk diagnostic).** This mask loses information at intersections
between indexed envelopes. It can remove entire directions if their signal
is confined to such intersections. Report the removed counts, remaining rank,
and conditioning. Light actually spilling across the envelopes can still bias
the estimates, as in :eq:`rf-profile-region`. This is equivalent to a joint
fit of the stated restricted objective only. The full unmasked likelihood
need not share its minimum. The reported disk uses each index entry's own
lattice and position. It never replaces them by a component average.

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_disk``
(angular metric, masks, direct sum and stationary gain).
``tests/theory/test_refine_profile.py::test_profile_region_code``
checks the mask used by the experiment. The partition and full fit are
validation diagnostics.

**A crossing near the rotation axis.** A detector envelope around
the *indexed* crossing cannot certify that its list of sources will
suffice after a lattice change. For an indexed vector :math:`\vec q`
write :math:`D=R^2-\delta^2`, with the notation of
:eq:`dif-omega-harmonic`. At fixed incident vector
:math:`\tilde{\vec k}` in the zero-angle frame, the equation is
:math:`F=\alpha\cos\omega+\beta\sin\omega-\delta=0`.
Where :math:`R>0` and :math:`D>0` there are two simple crossings
per revolution. For :math:`D<0` there is none. For a displacement
:math:`\vec a` of the reciprocal vector,

.. math::
    :label: rf-profile-tangent

    \begin{split}
       F_\omega^2\big|_{F=0}&=D, \qquad
       \delta(\vec q+\vec a)-\delta(\vec q)=
       -\vec q\cdot\vec a-|\vec a|^2/2-\tilde k_z a_z,\\
       |\Delta(R-|\delta|)|&\le
       (|\tilde{\vec k}_\perp|+|\tilde k_z|+|\vec q|)|\vec a|
                   +|\vec a|^2/2 .
    \end{split}

Square the harmonic and its derivative and add. Apply
:eq:`dif-omega-amplitude` and the triangle inequality to the change
in amplitude, and expand the quadratic term in Bragg's law. The
bound gives a sufficient test for the sign of :math:`R-|\delta|`
to stay fixed if its magnitude exceeds the right side. At a
tangency even arbitrarily small changes can create or destroy a pair.
A fixed pair of lists constructed only from real solutions can
therefore lose *all* light for an observed cell. A failed trial with
such a count has infinite cost. Never replace its mean by a fitted
background or a count floor.

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_tangent``
(harmonic, change in discriminant factors and a crossing pair at a tangent).

**Comparing the actual reflections.** Two orientations can give
the same number of real solutions and disagree on *which*
reflections have solutions. In the cubic simulation take
:math:`B=\beta I` and a list of Miller indices closed under the
proper cubic group. For display and scoring choose the proper cubic
operation :math:`C` bringing the simulated orientation :math:`U_t`
closest to the indexed orientation. Write :math:`E_t` for the
simulated strain in sample axes. With :math:`g_t` in those axes,

.. math::
    :label: rf-profile-labels

    (I+E_t)^{-1}U_t C B h = g_t(C h),\qquad
    \sum_h |V_f(h)-V_t(C h)| \ge
    \left|\sum_h V_f(h)-\sum_h V_t(h)\right|.

The identity uses :eq:`rf-profile-strain-contrast` and
:math:`CB=BC`. In this example :math:`C` is a signed permutation.
Check closure and one-to-one assignment on the input list. The flag
:math:`V` records whether a site and a specified reflection admit
a real crossing by :eq:`rf-profile-tangent`. Count a flag once,
regardless of the number of roots in the scanned interval or the
light the beam delivers. Apply the triangle inequality after
permuting the simulated flags. Verify that the fit remains on the
same symmetry branch. A sufficient condition is for both the index
and the fit to differ from :math:`U_t C` by less than
:math:`\pi/4` in rotation angle. Distinct proper cubic operations
are separated by at least :math:`\pi/2` since a nonidentity
proper signed permutation has trace at most one.

For example, consider the six signed unit indices with :math:`B=I`,
no strain and incident vector :math:`(5/7,0,0)` in zero-angle
axes, with :math:`R_A=I`. Take two rotations about :math:`y`
with cosine and sine :math:`(4/5,3/5)` and :math:`(3/5,4/5)`.
Their relative rotation has cosine :math:`24/25`. Both give
four valid indices. One admits the two :math:`x` indices and
the other the two :math:`z` indices. The :math:`y` indices are
valid for both. Thus equal counts alone miss four changed flags.

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_labels``
(cubic actions, angular separation, flag differences and direct
harmonic test of the exchange). The comparison of actual lists is
a simulation diagnostic.

**Can the measured frame response change a crossing?** For an
interior simulation fit with :eq:`rf-profile-full-frame`, let
:math:`V_f` be the nine entries of the response of the central
map to frame :math:`f`, reshaped as a matrix in row order.
For one indexed vector :math:`q_0` set :math:`g=R_A M q_0`,
:math:`Y_{:f}=R_A V_f q_0` and :math:`G=YY^T`. Thus :math:`G`
is the contraction of the marginal frame covariance of :math:`M`
with :math:`q_0` on both column indices, rotated by :math:`R_A`.
Write :math:`P=I-e_z e_z^T`, :math:`k=\tilde k` in these axes,
:math:`K=\|Pk\|>0` and :math:`w=g+k_z e_z`. For a test ratio
:math:`\tau>0` and coefficient radius :math:`t\ge0` define

.. math::
    :label: rf-profile-root-response

    \begin{split}
       z&=g^Tg+2k_z g_z,\qquad
       L=K^2\tau^2,\qquad m(g)=g^TPg-z^2/(4L),\\
       d&=2Pg-zw/L,\quad s^2=d^TGd,\quad
       b=t\sqrt{\operatorname{tr}G},\\
       E&=b^2+\big(2|z|b^2+(2\|w\|b+b^2)^2\big)/(4L),\\
       \sup_{\|u\|\le t}|m(g+Yu)-m(g)-d^TYu|&\le E,\qquad
       \sup_{\|u\|\le t}|d^TYu|=ts,\\
       R(g+Yu)^2&\ge K^2\max(0,\|Pg\|-b)^2 \quad(\|u\|\le t).
    \end{split}

Expanding the incident and outgoing wave vectors gives
:math:`R^2=K^2g^TPg` and :math:`\delta=-z/2`. Hence the margin
has the sign of :math:`\tau^2R^2-\delta^2`. With :math:`a=Yu`
the change in :math:`z` is :math:`2w^Ta+a^Ta`. Expanding the
square leaves, beyond the linear term,
:math:`a^TPa-(2z a^Ta+(2w^Ta+a^Ta)^2)/(4L)`. Apply
Cauchy--Schwarz to each row of :math:`Y` to obtain
:math:`\|a\|\le b` and to :math:`w^Ta` for the remainder.
The reverse triangle inequality gives the amplitude bound.
The linear supremum follows by taking :math:`u` along
:math:`Y^Td` when nonzero, with either sign.

Use :math:`\tau=1` for root existence or the renderer clip ratio
for entry into its clipped region. Check the amplitude guard
separately. When :math:`|m|>ts+E` the sign is fixed throughout
the ball. When :math:`|m|+E<ts` a direction in the ball takes the
margin to either side. The overlap case is inconclusive. Apply
these statements to **one** reciprocal vector at a time. The
directions attaining the individual bounds need not be the same.
A unit ball tests one measured linear response scale. It is not a
confidence set for the lattice. These results concern the exact
harmonic on the linear frame responses, with fixed index, geometry
and support. They do not bound changes after nonlinear refitting
or at an active constraint.

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_root_response``
(harmonic coefficients, polynomial remainder, covariance contraction
and extrema), ``tests/theory/test_refine_profile.py::test_profile_root_response_code``
(frame vectors and differentiation of the harmonic).

**Code:** :func:`anri.refine._profile._root_response`.

**A discrete starting trial across a tangency.** Here restrict only
the trial construction to the simulation geometry
:math:`\tilde k_z=0`, :math:`K=|\tilde{\vec k}|>0`.
Set :math:`\vec g=\matr R_A\matr M\vec q_0`,
:math:`r=|\vec g|`, :math:`\rho=|\vec g_\perp|>0` and
:math:`c=r/(2K)\in(0,1)`. Write
:math:`\vec u=\vec g_\perp/\rho` and
:math:`\vec w=\operatorname{sign}(g_z)\vec e_z`, using the positive
sign at zero. Then :math:`\vec g/r=\sin\psi\,\vec u+\cos\psi\,\vec w`
with :math:`\psi=\operatorname{atan2}(\rho,|g_z|)`. For a requested
ratio :math:`t>c` put :math:`\psi_t=\arcsin(c/t)`. The following
trial rotates one central map, keeping its density and sample-frame
rotation covariance unchanged.

.. math::
    :label: rf-profile-branch

    \begin{split}
       \frac{|\delta|}{R}&=\frac{c}{\sin\psi},\qquad
          d_* = |\psi-\arcsin c|,\\
       \matr M_t &= \matr R_A^T\,
          \operatorname{Rot}(\vec w\times\vec u,\psi_t-\psi)
          \,\matr R_A\matr M,\qquad
       \frac{|\delta_t|}{R_t}=t,\qquad
       \matr M_t^T\matr M_t=\matr M^T\matr M .
    \end{split}

Expanding the squared outgoing wave vector gives
:math:`|\delta|=r^2/2` and amplitude :math:`K\rho`.
At fixed length the two tangent circles on the unit sphere have
polar angle :math:`\arcsin c` from their respective poles. The dot
product with a point on either circle is largest on the nearer
hemisphere at the same azimuth, giving the shortest turn :math:`d_*`.
The rotation above sends the polar angle exactly to :math:`\psi_t`
and preserves the metric. It is the same trial for both signs of
:math:`\vec q_0` away from an equatorial tie. This is a geometric
distance, with no assertion about the most likely direction in the
fit. Check the amplitude guard of
:func:`anri.diffract.scatter.omega_solns_core` separately.

In a finite search use one frame width as a trial radius, testing
reflections within this angular distance of a tangency, and only
moves within that radius. This is a numerical choice for proposing
starts, with no bound on the error of the initial estimate. Test
:math:`t=1\pm 2^j\epsilon_c` for integers :math:`j\ge 1`, with
:math:`\epsilon_c` the renderer's arcsine clip distance. Stop on
each side when outside the radius or domain. A trial towards the
axis tests the missing pair, a trial away from it tests a real pair.
Neither uses a predicted truth label. Consider the unchanged
lattice too. A change of root can have a finite decrease even when
the derivative on the current side cannot see that reflection.
This finite set does not exhaust possible rotations.

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_branch``
(harmonic amplitude, nearest polar angle, proper rotation and
unchanged metric),
``tests/theory/test_refine_profile.py::test_profile_branch_code``
(target rings on both hemispheres with a rotated frame).

**Code:** :func:`anri.refine._profile._branch_trial`.

**A trial that accounts for the other reflections.** A rigid turn
is one way to change the ratio. The full sensitivity also tells us
which combinations of rotation and strain cost least to first
order in the log light. This is a proposal for a previously fitted
interior state. It has no new fitted quantities. Keep all other
sites, the intensity and the spread fixed. Let :math:`B` be the
principal block of the positive joint sensitivity on this site's
nine entries of :math:`M` in row order. It is positive definite
by restriction, including contributions from shared detector
addresses. Its quadratic is the change in the working metric.
It is not the observed change in the objective.

Use :math:`P,k,K,g,z,w,m,d` from :eq:`rf-profile-root-response`
at the **target** ratio :math:`\tau`. In particular
:math:`c=1/(4K^2\tau^2)` and :math:`m=g^TPg-cz^2`. Suppose the
current margin and its derivative are nonzero. Put
:math:`h=\operatorname{vec}((R_A^T d)q_0^T)` in row order. For the
tangent constraint :math:`m+h^Tp=0`, the unique minimiser of
:math:`p^TBp` and a correction along its line satisfy

.. math::
    :label: rf-profile-branch-metric

    \begin{split}
      p &= \frac{-m B^{-1}h}{h^TB^{-1}h},\qquad
      b=R_A\operatorname{mat}(p)q_0,\qquad v=w^Tb,\quad s=b^Tb,\\
      m(g+a b) &= m(1-a)+c_2 a^2+c_3 a^3+c_4 a^4,\\
      c_2 &= b^TPb-c(2zs+4v^2),\quad c_3=-4cvs,\quad c_4=-cs^2,\\
      D &= (4|c_2|+12|c_3|+32|c_4|)/|m|,\\
      D<1 &\Longrightarrow
      \exists!\,\alpha\in(0,2):m(g+\alpha b)=0,\qquad
      |\alpha-1|\le D .
    \end{split}

The chain rule gives :math:`d^TR_A\operatorname{mat}(p)q_0=h^Tp`.
Every other feasible tangent step is :math:`p+r` with :math:`h^Tr=0`.
The mixed term :math:`r^TBp` therefore vanishes. The difference
in the two quadratics is :math:`r^TBr`. The quartic follows from
:math:`z(g+a b)=z+2av+a^2s`. On :math:`[0,2]`, the absolute value
of the derivative of its nonlinear remainder is at most
:math:`D|m|`. The absolute value of the remainder itself is bounded
by :math:`4|c_2|+8|c_3|+16|c_4|\le D|m|`.
Divide by the initial margin. The resulting polynomial starts at
one, ends negative, and has derivative at most :math:`D-1<0`.
Substitution at its zero gives the stated displacement bound.

Use bisection on that interval for the number of significand bits
including the leading one. After :math:`l` exact bisections the
midpoint error is at most :math:`2^{-l}` by halving the interval.
In floating point check the resulting ratio by reprojecting the
full matrix. Require the amplitude guard and the intended side of
the tangency. Skip the proposal when the bound fails or the matrix
is inadmissible. Only the linear constraint has the minimum
quadratic guarantee. Compare the **actual** count loss with the
rigid candidates and the unchanged site by :eq:`rf-profile-replace`.
No continuous fit can be certified by that discrete comparison.

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_branch_metric``
(margin from the wave vectors, optimal tangent, polynomial and bounds),
``tests/theory/test_refine_profile.py::test_profile_branch_metric_code``
(exact constrained solve and polynomial root isolation).

**Code:** :func:`anri.refine._profile._branch_metric`.

**Cost of a one-population trial.** On a fixed list let :math:`y_{pi}`
be the sum of all the contributions of population :math:`i` at
address :math:`p`. Write :math:`F_p` for that address's contribution
to twice the count loss. For a proposed state :math:`a` of just
one population, with the old states denoted by :math:`x`, put

.. math::
    :label: rf-profile-replace

    \begin{split}
      z_{pi}&=\sum_{l\ne i} y_{pl}(x_l),\\
      \Delta_{ia}
        &=\sum_{p\in P_i}\left[
              F_p(z_{pi}+y_{pi}(a))-F_p(z_{pi}+y_{pi}(x_i))\right],
    \end{split}

where :math:`P_i` contains every tested address with a listed
source from :math:`i`, including sources currently dark. Other
addresses cancel. Sum the remaining light directly to avoid
cancellation when one population dominates. Recompute the footprint
at the candidate. A trial leaving any observed positive without
support has infinite cost. Two simultaneous changes have additive
costs only if the corresponding differences add, in particular on
disjoint lists. A sufficient implementation for overlapping lists
is to accept at most one change, then recalculate. The score for a
smaller region can prioritise proposals but the decrease must be
checked again on the intended objective. No discrete candidate
constitutes a fit. Re-evaluate the whole score and joint rank on
every accepted start and include all original continuous columns
in the following fit.

For repeated changes on the same finite set the source table is
reusable. Keep one column of nonnegative light from populations
outside that set and, separately, all alternative columns per tested
population, including its unchanged state. Discard entries only
when every one of that population's alternatives, including the
original, gives exact zero at that address. An address unaffected
by every alternative gives a constant term. At each address use an
exclusive sum from either side of the ordered population list plus
the outside light for :math:`z_{pi}`. The two ranges partition all
indices except :math:`i`. Use :eq:`rf-profile-replace` again for
each state. In exact arithmetic a sequence of strict decreases
among finitely many states must terminate and cannot cycle.
Check each selected cost again and stop on ties or a repeated state
in floating point. The result can depend on the order of changes.
This comparison makes no claim of discrete optimality beyond the
tested one-population changes or of continuous stationarity.

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_replace``
(partition by source, cancellation and a shared-cell counterexample).
This is a diagnostic using the existing light and count functions.

**Attributing a prediction difference.** After fixing a fit in a
simulation, set aside three disjoint sets of source labels. One
choice is the three sites whose rotation crossings disagree with
the simulation. A more local check keeps just the disagreeing
reflections, both signs and both branches, at those same sites.
Match the Miller indices as in :eq:`rf-profile-labels`. At fixed
address :math:`p` let :math:`z_p` be the *fitted* light outside
these sets. For label set :math:`i` let :math:`u_{pi}` and
:math:`v_{pi}` be its fitted and simulated light. Recompute the
window at the corresponding lattice. For :math:`S\subseteq
I=\{1,2,3\}` define

.. math::
    :label: rf-profile-pieces

    \begin{split}
       C(S)&=\sum_p F_p\!\left(z_p+\sum_{i\notin S}u_{pi}
                                     +\sum_{i\in S}v_{pi}\right),\\
       D_i&=\sum_{S\subseteq I\setminus\{i\}}
          \frac{|S|!\,(2-|S|)!}{3!}
             \big[C(S)-C(S\cup\{i\})\big],\\
       C(\varnothing)-C_{\rm sim}
          &=\sum_i D_i+C(I)-C_{\rm sim}.
    \end{split}

Here :math:`F_p` is the twice loss from :eq:`rf-profile-replace`
and :math:`C_{\rm sim}` evaluates **all** sources at the simulated
state. Walk from the fit to the three replacements in each of the
six possible orders. The changes telescope in each order. Exactly
:math:`|S|!\,(2-|S|)!` permutations put just :math:`S` before
:math:`i`. Averaging proves the identity and divides any overlap
effects symmetrically. In particular it holds per translation row
and for any fixed selection of addresses. If one set changes no
light its share vanishes. The signed shares can exceed the net
difference or oppose it. Require finite costs for every subset
before reporting them. Always sum the other light directly.

These are scoring diagnostics. No continuous parameters are
estimated and no truth is available to the optimiser. The
reflection-only substitution need not describe any lattice.
Even a whole-site replacement changes other quantities besides
the crossing flag. The result measures predictive sensitivity
on this observation list, without establishing causality or
showing that every relevant source has been included.

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_pieces``
(source partition, permutation weights, telescoping and a null
set of sources). Tested on fixed simulations at validation level.

**A trial near a change in the number of roots.** Write
:math:`\Phi` for the measured negative log likelihood up to a constant
and :math:`b=-\nabla\Phi` at a differentiable iterate. A proposal
:math:`p` with :math:`b^Tp>0` need not decrease the measured cost
when a root appears. Let :math:`V_i(z)` be the vector of validity flags
from :func:`anri.fwd.peak.hkl_to_k_omega`, for the current population
:math:`i` and every reflection in the input scan. Both signs have the
same validity. As a trial only, take the following steps in population
blocks. Let :math:`u` be the floating point spacing above one.

.. math::
    :label: rf-profile-crossing-step

    \begin{split}
       t_i &= \max\big(\{0\}\cup\{2^{-j}:
       j\in\mathbb N_0,\ 2^{-j}\ge u,\
       V_i(x_i+2^{-j}p_i)=V_i(x_i)\}\big),\qquad q_i=t_i p_i,\\
       d &= \begin{cases}
           q & b^T q \ge b^T p/2,\\
           p & \text{otherwise},
          \end{cases}
          \qquad
       -\left.\frac{d}{d\alpha}\,2\Phi(x+\alpha d)\right|_{\alpha=0}
             =2 b^Td\ge b^Tp>0.
    \end{split}

Substitution into the directional derivative gives the last line.
The slope check is necessary. For example, take :math:`p=(1,1)`,
:math:`b=(2,-1)` and :math:`t=(1/4,1)`. Their original dot product
is positive but the shortened one is negative. The choice of one
half retains at least half the predicted descent. At a fixed regular
point, all sufficiently small proposals preserve all flags by
continuity and finiteness of the list. The proposal then stays unchanged.
The flags are tested at endpoints only. No absence of intermediate
crossings is inferred.

Use this option on interior steps only. Check feasibility and apply
the original measured decrease test with the new slope at each
trial. Recompute the rank and the decrement with **all** columns
and **all** terms. No population is fixed in the fit. In particular a
sequence that merely approaches a tangency with a nonzero score cannot
be declared converged. The test does not make the model continuous at
the tangency or guarantee convergence. It can select a different local
minimum. Compare the unrestricted proposal and record the affected
population count.

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_crossing_step``
(slope and loss of descent under separate shortening),
``tests/theory/test_refine_profile.py::test_profile_crossing_step_code``
(new and lost crossings, both slope decisions).

**Code:** :func:`anri.refine._profile._crossing_step`.

**Diagnosing a rejected crossing step.** For two stored lattice
matrices :math:`M_0,M_f` separated by an accepted fraction
:math:`0<f\le1`, consider the exact line between them, extended
to unit length. Use :math:`g=R_A M_0q_0` and
:math:`b=R_A(M_f-M_0)q_0/f`. This is a diagnostic of the saved
line. Dividing a rounded update by a small number does not recover
the solver's original search vector bit for bit. Check the actual
decrease independently before attributing a rejection to a crossing.

Use :eq:`rf-profile-branch-metric` at :math:`\tau=1`. With
:math:`c_0=m(g), c_1=d^Tb` and the same higher coefficients as
there, for :math:`0\le t\le1`,

.. math::
    :label: rf-profile-chord

    \begin{split}
      M(t)&=M_0+t(M_f-M_0)/f,\qquad
      m(g+t b)=\sum_{j=0}^4 c_jt^j,\\
      |m(g+t b)-c_0|&\le\sum_{j=1}^4|c_j|,\qquad
      \left|\frac{d}{dt}m(g+t b)-c_1\right|
         \le\sum_{j=2}^4 j|c_j| .
    \end{split}

Substitute this arbitrary displacement into the amplitude and
Bragg term before expanding. Here the slope need not equal
:math:`-m(g)`. Both bounds follow term by term since each power
has magnitude at most one. A constant term strictly larger in
magnitude than the first bound rules out a sign change. A slope
strictly larger in magnitude than the second bound proves strict
monotonicity. In the latter case opposite endpoint signs give a
unique crossing between them. Check the amplitude guard separately.
These sufficient tests can leave unresolved cases. A change of sign
alone cannot give the loss jump or the direction of improvement.

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_chord``
(wave vectors, polynomial coefficients, both remainders and interval
witnesses). This is a diagnostic of saved states.

**Limiting one change in the harmonic.** Consider any interior
descent proposal :math:`p` for the count fit, including a secant
proposal. Here :math:`b=-\nabla\Phi`, :math:`d=b^Tp>0` and
:math:`W` is a positive definite inverse from the current normal
or its principal blocks. For a reflection take
:math:`m=m_r(g)` from :eq:`rf-profile-branch-metric` with ratio
:math:`r=1` or :math:`1-10^{-6}`. These are the validity and
derivative clip thresholds of
:func:`anri.diffract.scatter.omega_solns_core` when the amplitude
guard is inactive. In this calculation use the *actual* axial
component of the incident wave vector. Write :math:`a=\nabla_x m`
in all the free coordinates. Only the nine lattice coordinates
of its site can be nonzero. Consider regular points away from
the two thresholds.

.. math::
    :label: rf-profile-margin-step

    \begin{split}
      P &= I-p b^T/d,\qquad
      G=P W P^T + p p^T/d,\qquad G b=p,\\
      \nu &=-a^T p/m,\qquad \nu\ge1,\qquad
      \gamma=1/(2\nu),\qquad s=Ga,\qquad
      u=s\sqrt{(1-\gamma)/(a^Ts)},\\
      G'&=G-u u^T,\qquad p'=G'b=p-u(u^Tb),\\
      a^T p' &= -m/2,\qquad
      G'^{-1}=G^{-1}+
         \frac{\gamma^{-1}-1}{a^T G a}a a^T,\qquad
      b^T p'\ge\gamma\, b^Tp>0 .
    \end{split}

The first line uses :eq:`rf-secant` with displacement :math:`p`
and change :math:`b` solely to express the incoming proposal in
a positive metric. It does not enter the stored history.
For a nonzero vector :math:`v`, either :math:`p^Tv` is nonzero
or :math:`P^Tv=v`. This proves positivity. The linearised margin
at the original proposal is :math:`(1-\nu)m`. For a predicted
crossing, minimise the squared distance to :math:`p` in
:math:`G^{-1}` subject to retaining half the current linearised
margin. The correction must be proportional to :math:`Ga`,
because every difference with :math:`a^Tv=0` is orthogonal to
this direction. Solving this scalar equation gives the displayed
update. The inverse follows by multiplication. Thus the extra
quadratic vanishes on all directions tangent to this margin,
including changes of density and spread. Cauchy--Schwarz in
:math:`G` gives :math:`v^TG'v\ge\gamma v^TGv`, in particular
for :math:`v=b`. One half is a search convention, chosen to
leave the same distance to the two ends of the interval from
the present linearised margin to zero.

At each application choose the largest :math:`\nu` over the
current list. Continue with the new :math:`G,p`. Each product
uses the first line once and subtracts the preceding rank-one
terms. Stop when no linear crossing is predicted or the stated
budget of corrections has been used. A later update can move an
earlier margin again. The test only limits a *linearised* change.
Use :eq:`rf-profile-chord` to study an actual chord and test the
amplitude guard separately. A crossing or a change of window
membership can still occur.

**Anri's rule:** This is an optional proposal only. Keep the
original proposal on a numerical breakdown and record the
fallback. Require the measured decrease with the new slope,
and use the original full score, rank and decrement for stopping.
The correction never fixes a flag or removes a column or datum.
At a regular point it is inactive for all sufficiently small
steps. A limit at a discontinuity has no regular stationarity
certificate. Record all rejected and accepted fractions and
compare with the original proposal on the same fit.

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_margin_step``
(wave vectors, inverse, closest displacement and descent),
``tests/theory/test_refine_profile.py::test_profile_margin_step_code``
(validity, clip and successive corrections in the full metric).

**Code:** :func:`anri.refine._profile._margin_step`.

**How much of the score moves a crossing?** For the full joint
normal :math:`N>0` and negative gradient :math:`b` at a regular
interior state, take independent rows :math:`A` differentiating
the selected harmonic margins in :eq:`rf-profile-branch-metric`.
A single row at ratio :math:`1` measures motion of validity,
and one at :math:`1-10^{-6}` measures motion of the derivative
clip. Use the actual beam including its axial component. Report
the chosen rows. Opposite Miller indices can give identical rows,
so check the rank. Put :math:`G=N^{-1}`. For any requested
first-order changes :math:`w`, minimise the working quadratic
:math:`p^TNp/2-b^Tp` subject to :math:`Ap=w`.

.. math::
    :label: rf-profile-margin-score

    \begin{split}
      S &= A G A^T,\qquad z=A G b,\qquad
      p_w=G b+G A^T S^{-1}(w-z),\\
      D_{\parallel} &= p_0^T N p_0 =
         b^T G b-z^T S^{-1}z,\qquad
      p_w^T N p_w=D_{\parallel}+w^T S^{-1}w,\\
      D_{\perp}&=z^T S^{-1}z,\qquad
      D_{\perp,i}=z_i^2/S_{ii}.
    \end{split}

Stationarity in :math:`p` gives :math:`Np=b+A^T\lambda`.
Left multiplying by :math:`AG` yields the multiplier system.
The Gram matrix :math:`S` is positive definite since :math:`A^T`
is injective. The strict quadratic has a unique minimum.
The difference :math:`p_w-p_0` is orthogonal in :math:`N` to
every direction leaving the margins unchanged, including
:math:`p_0`. Setting :math:`w=z` proves the decomposition.
Using a single row gives the last quantity, the decrease in
squared decrement for that row alone. The individual quantities
need not add. With :math:`b=0`, :math:`w_i=-m_i` and only row
:math:`i`, the minimum displacement to the linearised surface has
length :math:`|m_i|/\sqrt{S_{ii}}` in this metric.

This gives a diagnostic of a stalled fit. A large
:math:`D_{\parallel}` means a near-tangency alone cannot explain
the remaining first-order score. A large :math:`D_{\perp}` says
which part of the score moves these margins. Neither ratio is
an uncertainty. No projection is used for stopping. Retain all
columns and report the full decrement and smallest scaled
eigenvalue.

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_margin_score``
(quadratic in scaled singular directions and a non-orthogonal pair
of margin rows). This is a fixed-state diagnostic.

**At one continuous clip.** Suppose a single regular scalar
margin :math:`m` separates two smooth pieces of the loss that
agree on :math:`m=0`. Assume every other choice, including the
windows and validity, stays fixed. Choose one common positive
metric :math:`N` and :math:`a=\nabla m\ne0` at the surface. The
two negative gradients :math:`b_+,b_-` are limits from the
positive and negative sides. Their difference annihilates the
tangent space by differentiating the common restriction. Hence
:math:`p_0` in :eq:`rf-profile-margin-score` for :math:`A=a^T`
is the same on both sides. Let :math:`S=a^TGa`,
:math:`\beta_\pm=a^TGb_\pm/S`. The largest first-order decrease
in the unit ball has square

.. math::
    :label: rf-profile-clip-descent

    D_{\rm clip}=D_\parallel+
                   S\max(0,\beta_+,-\beta_-)^2 .

Indeed a displacement with :math:`a^Tp=w` uses at least
:math:`w^2/S` of its squared norm on the normal. Its best
tangential contribution is
:math:`\sqrt{D_\parallel}\sqrt{1-w^2/S}` by Cauchy--Schwarz,
attained along :math:`p_0` when nonzero. Add
:math:`\beta_\pm w` on the corresponding half interval. A
nonpositive normal gain is maximised at zero. Otherwise the
two-component Cauchy--Schwarz bound is attained by aligning with
the two nonnegative coefficients. At first-order stationarity one
needs zero tangent score and :math:`\beta_+\le0\le\beta_-`.
A single automatic derivative at the clip need not test this.
Nearby ordinary gradients are diagnostics only. A discontinuous
loss of a reflection or a window change violates the hypotheses.

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_margin_score``
(one-sided directional maxima). This is a diagnostic of the
unchanged score and normal.

**Testing validity alone.** The angular clip in
:func:`anri.diffract.scatter.omega_solns_core` is continuous.
For a fixed list of frame windows the sensitivity can change at
the clip even when exactly the same reflections remain present.
Consider, for example, :math:`k=(1,0,0)` in reciprocal length
units, a reciprocal vector :math:`(v,0,0)` on the turntable at
zero angle and :math:`e=10^{-6}`. Rotate the vector about
:math:`z`. The outgoing squared length has to remain one, giving
:math:`v^2+2v\cos\omega=0`. Write :math:`\nu_r` for the rate in
:eq:`rf-profile-margin-step` at threshold :math:`r`. Then

.. math::
    :label: rf-profile-clip-trial

    \begin{split}
     v&=2-3e,\qquad p_v=2e,\qquad
     \rho(v)=v/2<1-e<\rho(v+p_v)<1,\\
     m_r&=v^2-v^4/(4r^2),\qquad
     0<\nu_1<1<\nu_{1-e}.
    \end{split}

Thus the same proposal can be accepted by the validity screen
and shortened by the clip screen even though the entire chord
keeps the reflection. Allow :eq:`rf-profile-margin-step` to
test only :math:`r=1`. Positivity and the slope inequality hold
for every choice of rows by the same rank-one identity. This
changes only the proposal. The renderer still uses the two
original thresholds and the actual likelihood decrease is
required. Crossing the clip may be helpful if both one-sided
slopes favour it. It may also cause rejection or lead to a
nonsmooth limit. In the latter case apply the directional test
in :eq:`rf-profile-clip-descent` and state the remaining full
score. A clipped reflection must be reported.

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_clip_trial``
(exact chord and both predicted rates),
``tests/theory/test_refine_profile.py::test_profile_margin_step_code``
(comparison of the two proposal rules by independent primal solves).

**Code:** :func:`anri.refine._profile._margin_step`.

**Comparing the two sides.** For a diagnostic, project one
measured lattice to the clip by :eq:`rf-profile-branch-metric`.
Use a positive metric on that site's nine lattice coordinates,
keeping other parameters at their measured values. Let :math:`x_*`
be that point. Take a line towards the original lattice :math:`x_0`
when it is on the positive side. For the other side reverse the
line direction. Write :math:`\rho=|\delta|/R` for the harmonic
ratio, :math:`e=10^{-6}` and :math:`\tau=1-e`. The scale below
makes the displacement to the original point one unit per clip
width in **endpoint ratio**. The ratio need not be affine.
Check the amplitude and the actual side at each trial with
:eq:`rf-profile-chord`.

.. math::
    :label: rf-profile-clip-line

    \begin{split}
      v&=\frac{e(x_0-x_*)}{\tau-\rho(x_0)},\qquad
      x(t)=x_*+tv,\qquad P(t)=2\Phi(x(t)),\\
      s_\pm(h)&=\frac{P(\pm 2h)-P(\pm h)}{\pm h},\qquad
      \left|s_\pm(h)+2 b_\pm^Tv\right|\le \frac32 h L_\pm .
    \end{split}

Here :math:`h>0`, :math:`\rho(x_0)\ne\tau` and
:math:`a^Tv>0`. Assume the corresponding smooth branch extends
from the surface through :math:`2h` on its side and the
derivative of :math:`P` is Lipschitz there with constant
:math:`L_\pm`. The difference quotient averages the derivative
between :math:`h` and :math:`2h` in distance from the surface.
Integrating the bound :math:`L_\pm t` gives the right hand side.
Neither evaluation needs an automatic derivative on the clip.
For a local minimum along the line the limiting left slope must
be nonpositive and the limiting right slope nonnegative.
Without a bound on :math:`L_\pm`, report finite differences as
measured comparisons only. Evaluate an actual displacement from
:math:`x_0` with :eq:`rf-profile-replace`. A decrease is evidence
against optimality at the starting point. It is not a joint
stationarity test and does not imply a decrease when detector
windows move.

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_clip_line``
(endpoint scale, chain rule and the sharp integral bound on
each side). This is a fixed-window diagnostic.

**Filter (angular start).** To test this failure on the simulated
disk, a separate starting fit may use the indexer's ``etacut`` on the
absolute sine of the *pixel* eta, read from the lab origin. Construct
the complete-frame eligibility and perimeter before taking this
subset. This removes cells most sensitive to a change in branch,
but can reduce directional information and does not guarantee
regularity. Report the cell count, rank and tolerance of this fit.
Then reintroduce the full set and redo the convergence test. The
two objectives need not have the same minimiser.

This diagnostic may also be run on the complete spatial disk, with
one angle cut applied to **every** detector address including
intersections. Keep the original grouping labels before this filter.
For a fixed geometry the lab-origin angle depends on the address,
so retaining a fixed set of score terms preserves the zero expectation
in :eq:`rf-profile-score` by linearity, subject to the same assumptions
about source selection. A filtered joint fit includes the sum over
all contributors at every retained address and uses the same rank,
stationarity and frame checks. Keep separate records for the angular
start, the uniformly filtered diagnostic and the all-angle problem.
The rank and the score on one set cannot certify either of the
others. Retrieving the missing terms requires a fresh all-angle
evaluation.

**Predicting the cells outside an angular selection.** Use the
complement of the pixel mask on the original complete-frame
classification. Every retained, shared or excluded address keeps
its own recording event. Consider first a fixed prediction
:math:`\mu>0` and a true incident mean :math:`\lambda>0` for one cell.
Condition on all *other* incident counts, so that :math:`A_p,D_p`
in :eq:`rf-profile-footprint` are fixed. Write
:math:`L_p=\ell_p(\lambda)-\ell_p(\mu)` with zero for an unused
outcome. Set :math:`h_\lambda=\lambda(u_\lambda+p_c(\lambda))` and
:math:`B=u_\lambda(\mu-\lambda)+h_\lambda\log(\lambda/\mu)`.
Then the expectation over the incident count at this cell is

.. math::
    :label: rf-profile-complement

    \begin{split}
       \operatorname E_\lambda L_p&=
       \begin{cases}
           B+q_\lambda\log(q_\lambda/q_\mu) & A_p=1,\\
           B+u_\lambda\log(u_\mu/u_\lambda) & A_p=0,\ D_p=1,\\
           0 & D_p=0
       \end{cases}
       \quad\ge 0 .
    \end{split}

Above the cut the factorials cancel and the ordinary log ratio
is affine in the count. Its unnormalised tail mean is :math:`B`
by the shifted first moment in :eq:`rf-profile-footprint`.
For the first line include the probability of the censored bin.
For the second use the conditional tail probabilities and multiply
by the probability that the tail is observed. In either probability
vector, summing :math:`a\log(a/b)-a+b` gives the same log ratio
mean since the two vectors each sum to one. Each summand is
nonnegative, having derivative :math:`(b-a)/b` in :math:`b` and
minimum zero at :math:`b=a`. No independence of adjacent score
terms is needed for summing the expectations. At zero light use
the limits when they exist. A recorded count with an unrepresentably
small prediction fails the comparison by :eq:`rf-profile-score`.

For measured comparisons use the realised twice costs on both
sets. Additive constants cancel between predictions on the same
addresses. Sum the light of all contributing groups **before**
applying the count term. Keep the two address counts and all
uncovered positives explicit. If the index, population selection
or any starting fit used the same scan, a smaller measured cost
on the complement need not be an independent predictive gain.
A forward replay at the simulation parameters is a reference. It
need not give the true mean if the original renderer, source list
or finite windows differ.

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_complement``
(Poisson probability ratios, censored and truncated mean losses and
minimum). The comparison of fitted states is a validation diagnostic.

**Independent photon draws on the same scan.** Let :math:`\mathcal F`
include the primary recording, index, fixed instrument and specimen,
the two estimates, a list :math:`P` of detector addresses and every
choice used to make the two light predictions :math:`\mu_{0p},\mu_{1p}`.
Use the same forward model, source list, calibration and :math:`P`
for both estimates. No test draw can enter any of those choices.
This comparison asks about the two maps on :math:`P`. It does not
test the response on other cells. For example, take all the recorded
and perimeter addresses of the primary scan. A fixed partition of
:math:`P` may separate addresses gaining a group of contributors
from those whose group list stays unchanged.

In each of :math:`n\ge2` conditionally independent and identically
distributed new scans, determine the recording and perimeter events
on the **whole frame before restriction** to :math:`P`.
Use :eq:`rf-profile-score` including the zero term for an unused
outcome. Let :math:`R_p(\mu)` denote the expectation of the right
hand side of :eq:`rf-profile-complement` over the other incident
counts given :math:`\mathcal F`. For finite second moments,

.. math::
    :label: rf-profile-predict

    \begin{split}
       Z_j&=2\sum_{p\in P}\{\ell_{jp}(\mu_{1p})-\ell_{jp}(\mu_{0p})\},
       \quad \bar Z=n^{-1}\sum_j Z_j,\\
       \operatorname E[\bar Z\mid\mathcal F]
       &=2\sum_{p\in P}\{R_p(\mu_{0p})-R_p(\mu_{1p})\},\\
       \operatorname{Var}(\bar Z\mid\mathcal F)
       &=\operatorname E\left[\left.
         \frac{\sum_j(Z_j-\bar Z)^2}{n(n-1)}
         \right|\mathcal F\right].
    \end{split}

Subtracting the log ratios to the same true law cancels its
log probability on each outcome. The tower property and linearity
give the mean. For the variance, centre at the common conditional
mean, subtract :math:`n` times the squared centred average from the
sum of squares, and use zero cross moments between distinct draws.
Retain the covariance between addresses and between the two
predictions by differencing on each complete draw. A positive
mean favours the second prediction. Report the individual results
and the standard error estimated from draws. Do not treat pixels
or sites as independent repeats or claim a confidence level from
a few draws. Report any unsupported positive before interpreting
a finite difference. Primary-scan differences are a separate
replay check and cannot be pooled with these draws.

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_predict``
(outcome ratios, dependence within a scan and independent draw
moments). This is a validation statistic using the count terms
of :eq:`rf-profile-score`.

**Comparing batches of count terms.** The count formulas are
pointwise, but the positive series in :eq:`lik-saturated-series`
has a common stopping iteration across an array. Let :math:`x`
denote an argument evaluated by this series, :math:`a_0=1`,
:math:`a_j=a_{j-1}/(d+j)` and :math:`T_k=\sum_{j=0}^k a_j x^j`.
For :math:`0<x<d+k+1` its relative remainder bound is

.. math::
    :label: rf-profile-batch-tail

    B_k(x)=\frac{a_k x^k}{T_k}\frac{x}{d+k+1-x},
    \qquad
    B_k'(x)=\frac{a_k x^k}{T_k}
      \left(\frac{d+k+1}{(d+k+1-x)^2}
      +\frac{\sum_{j=0}^k(k-j)a_jx^j}{(d+k+1-x)T_k}\right)>0.

The derivative follows by the product rule. Set the bound to
infinity for :math:`x\ge d+k+1`. With one common :math:`d`, the
largest argument **in the series branch** therefore determines
the stopping iteration for a prescribed relative error in exact
arithmetic. For a check against one large evaluation one may
repeat that argument in an extra lane of every batch and discard
that lane before any reduction. Include the fallback argument
used for unconditional terms when present. This leaves each
measurement in the comparison once. Do not mix in values computed
by the other incomplete gamma branch. In floating point, changing
batch sizes can otherwise change the last terms of the compensated
sum. Check equality on the same inputs and examine discrepancies
from summation, the stopping comparison or the compiler separately.

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_batch_tail``
(relative remainder and derivative for arbitrary series length).
The fixed-prediction memory check is a validation diagnostic.

**Paired comparison of detector selections.** Use two converged
interior fits, with the same populations and the same indexing basis.
This check concerns sensitivity to the angular filter above. A
difference can also come from the finite window in
:eq:`rf-profile-footprint`, a change in source coverage, or another
local minimum. For fit :math:`k=1,2` let :math:`b_{kr}` be its score
from physical frame :math:`r` (zero if absent). At one population
let :math:`T_k` be the derivative of the polar readout expressed
as the nine entries of the rotation matrix divided by
:math:`\sqrt2` and the six independent entries of strain. Then

.. math::
    :label: rf-profile-paired

    \begin{split}
       z_{kr}&=T_k H_k^{-1}b_{kr},\\
       \widehat C_{\Delta}&=\sum_r(z_{2r}-z_{1r})(z_{2r}-z_{1r})^T,\\
       \widehat C_{\Delta}&=\widehat C_2+\widehat C_1
             -\sum_r(z_{1r}z_{2r}^T+z_{2r}z_{1r}^T).
    \end{split}

Stack both estimating equations for the same scan. Each depends
only on its own parameters, so the stacked sensitivity is block
diagonal. Its **frame scores** need not be independent between
fits. Applying :eq:`rf-profile-frames` to the stacked system
and subtracting the two readouts proves the formula. Its
rotation trace is the sum, over acquisition rows of length
:math:`n`, of :math:`n e_Q^2` in :eq:`rf-width-readout` with
the frame responses as probes. The same applies to the strain
diagonal. The factor :math:`n` undoes the probe average and
therefore includes any padding. Retain the measured change and
both individual noise estimates. These conditional estimates
omit errors in the index, model and detector. This comparison
makes no statement about a confidence level.

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_paired``
(block sensitivities, common and missing frames and cross terms),
with the differential and code checks of :eq:`rf-width-readout`.
This is a validation diagnostic.

The same issue arises for a change in recovered contrast, even
with the same list of site pairs. Use a fixed set of simulated
differences with nonzero squared norm. Hold the symmetry choices
fixed and use differentiable readouts. At each fit separately,
compute :math:`g_{ki}` by :eq:`rf-profile-contrast-score` or
:eq:`rf-profile-strain-score`. For these readouts let
:math:`u_{kir}` be the response to frame :math:`r` in the three
turn or six strain coordinates at site :math:`i`. Then

.. math::
    :label: rf-profile-paired-slope

    \begin{split}
        p_{kr}&=\sum_i g_{ki}^Tu_{kir},\\
        \widehat V_{\beta_2-\beta_1}
          &=\sum_r (p_{2r}-p_{1r})^2
            =\widehat V_{\beta_2}+\widehat V_{\beta_1}
               -2\sum_r p_{1r}p_{2r}.
    \end{split}

The chain rule gives the first line. Differentiate the difference
with respect to the same whole-frame weights in both fits and use
:eq:`rf-profile-paired` for a scalar readout. Squaring proves the
second equality. The estimated variance is zero for identical
responses. Subtracting the two variances instead would give zero
even for opposite responses of equal size. Reindex before taking
differences and use zero for an absent frame. Use a common ordering
of both the sites and the physical frames in a numerical check.

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_paired``
(shared weights, two different sensitivities and the two equality
cases). This comparison of estimates is a validation diagnostic.

**Adding both potential branches.** Keep the original detector
ownership masks. Inside any affected component, augment the
*source* list for a tile near the axis. Take the nominal reading
:math:`\vec r` of its central pixel and the midpoint of the extreme
frame centres, solely as a search coordinate. Use the same angular
scale :math:`\theta\in(0,\pi/2)` as the coarse orientation grid.
For :math:`|\sin\eta_{\rm tile}|\le\sin\theta` also include both
branches of each indexed vector satisfying

.. math::
    :label: rf-profile-pole

    \begin{split}
       |\vec q-\vec r|&\le 2\sin(\theta/2)|\vec r|,\\
       |\vec q-\vec r|^2&=(|\vec q|-|\vec r|)^2+
         4|\vec q|\,|\vec r|\sin^2(\angle(\vec q,\vec r)/2),\\
       |\vec q-\vec r|&\le |(\matr M-\matr I)\vec q|
                              +|\matr M\vec q-\vec r|.
    \end{split}

The first line defines a finite search. By the cosine rule the
angular test is exact at equal radii. By the triangle inequality
it includes any pair for which the last upper bound is within
the radius. This is no universal bound on missing tails. Form a
set union on (tile, population, reflection, branch), then evaluate
each distinct crossing using the current lattice and the original
integral over each detector cell. A geometrically absent branch
contributes zero. The radius is a numerical support choice. It
adds no ties between populations, does not move eligibility and
does not extend the physical width of any peak. Report which
components require the extra support, any remaining dark recorded
cells and the effect of this change. Check for active clipped roots
before accepting an angular result as a physical measurement
(:eq:`dif-omega-harmonic`). Matching a simulator with a clipped
root is at most a test of that simulator. A certificate on one
smooth branch does not exclude other minima.

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_pole``
(angular and displacement inequalities),
``tests/theory/test_refine_profile.py::test_profile_pole_code``
(both signs, absent sources and duplicate elimination).

**Code:** :func:`anri.refine._profile._pole_union`.
The camera readings use :eq:`rf-statistic` and the indexer's
:func:`anri.index.data.pixel_angles`.

**A beam bound for the added branches.** A reciprocal match alone
can suggest a source very far from the beam. Evaluating a folded
profile there can overflow even in the derivative of a zero machine
value. Do not repair nonfinite entries of a normal matrix by setting
them to zero. For stationary translation, take the extreme **frame
edges** of an angular tile and let :math:`\omega_m,h` be their
midpoint and angular half width (radians). With :math:`a` the voxel
side, :math:`b` the horizontal top-hat width, :math:`\sigma>0` the
beam blur and :math:`0<q<1`, let :math:`u_m` be the signed horizontal
distance of the site centre from the beam at :math:`\omega_m`. Set
:math:`\rho=\|(\matr R_A p+t_A)_{xy}\|` using :eq:`frm-reduce`.
Retain all original pairs. For **new** pairs in :eq:`rf-profile-pole`,
an optional finite support uses

.. math::
    :label: rf-profile-pole-beam

    \begin{split}
       B &= {\bf1}\{|u_m|\le b/2 + a+\sigma\sqrt{-2\log q}+\rho h\},\\
       \sup_{\omega\ {\rm in\ tile}}|u(\omega)-u_m|&\le\rho h,\\
       B=0\quad&\Longrightarrow\quad
       W(\omega)\le
       \frac{a^2}{\sqrt{2\pi}\sigma\cos\alpha}\,q
       \quad\text{throughout the tile}.
    \end{split}

The speed of the turning point per radian is :math:`\rho`. A
rotation preserves its length and taking the beam projection cannot
increase it. Integrate over at most :math:`h`. The horizontal
projection of a point in the square differs from its centre by
at most :math:`a/\sqrt 2\le a`. If the test fails, subtracting
the furthest box edge still leaves at least
:math:`\sigma\sqrt{-2\log q}` in the Gaussian. Bound that density
by its value there, average over the box (or use the point limit),
integrate over the square, then apply :eq:`int-beam-weight`.
The vertical fraction is at most one. For a nonnegative integrand
the same bound times its integral without the beam bounds the
omitted integral with the beam. No centre sampling of a frame is
used for the predicted light.

This is an absolute bound on the physical illumination only. The
Lorentz factor need not stay bounded at a tangent. It does not bound
rounding in the simulator, the fitted lattice error or a derivative.
Use :math:`q` equal to float64 machine epsilon and repeat with its
square as a wider support control. The original additive design
remains available. Check it for nonfinite derivatives and report
any failure. Only select between **source lists** before evaluating
the objective. Never gate on the realised count, derivative or
candidate step.

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_pole_beam``
(speed, projections, Gaussian bound and area),
``tests/theory/test_refine_profile.py::test_profile_pole_beam_code``
(frame edges, translations and union).

**Code:** :func:`anri.refine._profile._pole_beam`,
:func:`anri.refine._profile._pole_union`.

**Restoring intersections.** Count the covered components
:math:`m_p=\sum_j I_{pj}`, retaining counts and photons separately for
:math:`m_p=0,1,\ldots`. Then :math:`\sum_j R_{pj}={\bf1}_{m_p=1}`.
An uncovered recorded count has no prediction under these envelopes.
A count with :math:`m_p>1` is deliberately left out of
:eq:`rf-profile-disk`. To test its effect, restore its **one** term
of :eq:`rf-profile-score` with the sum of all its covering components'
light, keeping the support, the cell eligibility and each component's
tile contributors fixed. Cells outside the union remain excluded.

Write :math:`\vec j_{pj}` for the derivative of the logarithm of the
**total** light with respect to the parameters of component :math:`j`.
Use a zero row for an absent component. The numerator is the derivative
of that component's light, the denominator the sum of all covering light.
Concatenate these rows to form :math:`\vec j_p`. For a finite score and
positive total at every recorded cell, define

.. math::
    :label: rf-profile-overlap

    \begin{split}
    \vec b_j &=\sum_{p:m_p>0}s_p\vec j_{pj},\qquad
    \matr H=\sum_{p:m_p>0} w_p\vec j_p\vec j_p^T,\qquad
    \matr H_{jj}=\sum_{p:m_p>0} w_p\vec j_{pj}\vec j_{pj}^T,\\
    \matr B_j&=\sum_{p:m_p=1} w_p\vec j_{pj}\vec j_{pj}^T,\qquad
    \matr P_j=\sum_{p:m_p>0}m_p w_p\vec j_{pj}\vec j_{pj}^T,\qquad
    \matr B=\bigoplus_j\matr B_j\ \preceq\ \matr H\ \preceq\
      \matr P=\bigoplus_j\matr P_j .
    \end{split}

Here the derivatives are column vectors. The first inequality adds
positive semidefinite outer products, as the weights in
:eq:`rf-profile-score` are nonnegative. For the second, apply both
matrices to a trial displacement and set
:math:`a_j=\vec j_{pj}^T\vec v_j` for each covering component. The
difference on that cell, divided by its weight, is
:math:`m_p\sum_j a_j^2-(\sum_j a_j)^2=\sum_{j<k}(a_j-a_k)^2`.
Indeed each square on the right occurs :math:`m_p-1` times. Thus the
independent measurements give a lower bound while separate products
on shared cells alone can miss both signs of cross terms. When using
separate component renders for a shared cell, combine all light before
taking even one derivative of the loss.

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_overlap``
(mask counts, summation before differentiation and both quadratic bounds).

**Shared detector addresses.** Number the shared cells before splitting
their contributions. Each block :math:`T` of component :math:`j`
selects a list of these cells by a matrix :math:`\matr E_{jT}` of
distinct coordinate rows, with zero rows for padding. All sources of
that component for one cell are in one block. Let :math:`\vec l_{jT}`
be their summed light and :math:`\matr K_{jT}` its raw derivative.
For shared cells with multiplicities :math:`m_p`, the joint calculation is

.. math::
    :label: rf-profile-address

    \begin{split}
    \sum_{j,T}\matr E_{jT}^T\matr E_{jT}
      &=\operatorname{diag}(\vec m),\qquad
    \vec\mu=\sum_{j,T}\matr E_{jT}^T\vec l_{jT},\qquad
    \matr J_{jT}=\operatorname{diag}(\matr E_{jT}\vec\mu)^{-1}
                  \matr K_{jT},\\
    \sum_{j,T}\sum_{p\in(j,T)} \frac{\ell_p(\mu_p)}{m_p}
      &=\sum_p\ell_p(\mu_p).
    \end{split}

Each coordinate occurs exactly :math:`m_p` times. Thus the product
counts visits, the scatter adds the model light and the divided losses
sum to the loss counted once. Differentiating the **total** log light
on the selected coordinates gives the third identity. Use the full
score and weight on every visit in :eq:`rf-profile-blocks`. Only the
reported loss is divided between visits. Padding has no score, weight,
light or loss. A dark missing cell with zero derivative may use denominator
one. A dark recorded cell makes the trial invalid.

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_address``
(duplicate counts, joint differentiation and loss partition),
``tests/theory/test_refine_profile.py::test_profile_address_code``
(repeated sources, inactive slots and reordering).

**Code:** :func:`anri.refine._profile._add_light`,
:func:`anri.refine._profile._shared_terms`.

**A second envelope for uncovered cells.** A scan can have cells
outside the entire first design. For a simulation check, let
:math:`\widetilde I_{pj}` use the same indexed populations and cuts
with a wider omega margin. For a support of :math:`2k-1` frames,
:func:`anri.fwd.render._select_margin` gives :math:`k` frame steps
in omega. Use :math:`4k-1` frames for exactly twice this radius. Keep
the other two detector widths unchanged. Use

.. math::
    :label: rf-profile-complete

    Z_p=\prod_j(1-I_{pj}),\qquad
    I^+_{pj}=I_{pj}+Z_p\widetilde I_{pj},\qquad
    m_p^+=m_p+Z_p\widetilde m_p,\qquad
    {\bf1}_{m_p^+=0}=Z_p\prod_j(1-\widetilde I_{pj}).

The two terms are disjoint, since :math:`I_{pj}Z_p=0`.
If the old design covers a cell nothing changes. Otherwise the new
design applies there in full. Decide this **on coordinates** and include
both recorded and eligible missing cells. Preserve the original
whole-frame test and sum all covering light with the applicable width.
Apply :eq:`rf-profile-address` to the added cells too, even a cell
visited just once. The original :math:`\matr B` still bounds the
joint sensitivity from below because the new terms are nonnegative
outer products. Use :math:`r=\max_p m_p^+` in the upper bound.
Check the uncovered count again. Coverage says nothing about a particular
source assignment or the light beyond a finite envelope. This experiment
cannot bound the bias on **already covered** cells from an omitted
source. Counting the whole recorded file also does not turn a conditional
score into a likelihood of every latent count.

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_complete``
(disjoint supports, doubled radius and single visits).
The choice of envelope is a validation control.

**Checking contributions to an address that is already covered.**
Coverage alone can miss an entire population. For a finite simulation
check work at one fixed lattice, including the intensity and spread,
and one address :math:`p`. Enumerate the sources :math:`s` as the
population, Miller index and crossing sign, within the sweep containing
:math:`p`. A source may be listed at most once for this address.
Let :math:`W_s` be the original selection and window indicator
of :eq:`rf-profile-window`. Write :math:`G_s` for whether that source's
group visits the address under the refinement rule, and :math:`T_s`
for inclusion of that particular source by the group's list of tiles.
The two tests can discard different contributions. Take the
nonnegative, unwindowed light :math:`Y_s` from the same integral for
every comparison. In particular use the same frame edges.

.. math::
    :label: rf-profile-support-audit

    \begin{split}
      L &= \sum_s W_sY_s,\qquad
      A = \sum_s G_sT_sW_sY_s,\qquad U = \sum_s G_sT_sY_s,\\
      H &= \sum_s(1-G_s)W_sY_s,\qquad
      J = \sum_sG_s(1-T_s)W_sY_s,\qquad
      B = \sum_sG_sT_s(1-W_s)Y_s,\\
      L-A &= H+J\ge 0,\qquad U-L = B-H-J,\\
      L=A &\iff G_sT_s=1\quad\text{for every }s\text{ with }W_sY_s>0 .
    \end{split}

For each source the indicator for a missing contribution is
:math:`1-G_sT_s=(1-G_s)+G_s(1-T_s)`. These events are disjoint.
Subtract the retained finite-window term from each of the two sums.
Nonnegativity gives the equivalence. In particular equality of the
**unwindowed** total and the original light does not imply a complete
list. Contributions outside the original windows can cancel omissions.
An address where the two simulated integers agree is an even weaker
test. Two distinct means can give the same count under a common key.

For a separate rounding check let :math:`r_s` be the ratio of the two
positive intensity factors multiplying the same source integral.
On any common list with positive total, the ratio of totals is a
weighted average of the :math:`r_s`, with weights proportional to
the original terms. It lies between their minimum and maximum. This
bound on light gives no deterministic bound of one count on the change
under a pseudo-random draw.

Check a disputed address by starting from every source selected by the
original sweep at the tested parameters. Intersect the actual sensor
windows with the address, then look up the group and tile indicators
by source identity. The comparison can be streamed in arbitrary batches
by additivity. It certifies the finite list only at the tested state
and coordinates. An audit using the simulated truth is restricted to
validation. An expansion for fitting must use the index or a measured
fit, and retain every previous source. Recompute the rank and the score
on the new lists. Even adding positive light to an existing address
can reduce a score derivative because the total in its denominator
changes.

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_support_audit``
(indicator partition, positive terms, cancellation and strength ratios).
The enumeration is a validation comparison of :eq:`rf-profile-window`
and :eq:`rf-profile-address`.

**Completing the list at a measured state.** Use this simulation
check only for the increasing sweeps with fixed translation in
:eq:`rf-profile-window`. Start with **all** the sources selected by
the forward renderer on each sweep at one measured anchor, with the
actual case's beam, window classes and exposure. For each of their
active frames, including a class clipped by either end of a sweep,
let :math:`q=(n,S_n,F_n)` and :math:`b=(0,s_0,f_0)`. Here :math:`n`
is the absolute frame and the subscript refers to that frame. Obtain
the detector centres from the same conditional integral on the sweep.
For a sweep of length :math:`V` one can request :math:`2V+1`
single-pixel origins, since :math:`-1\le c\le V` gives
:math:`0\le i-c+V\le 2V` at every local frame :math:`0\le i<V`.
Use the actual class to select the frames. A centre outside the sweep
has insertion frame :math:`-1` or :math:`V` however far away it is.
A fixed angular distance from the indexed crossing need not cover all
these frames.

Consider an occupied tile of odd sizes with integer centre :math:`m`
and integer half widths :math:`a`. Overlap with the **full** tile
is a sufficient test for inclusion, even at a sensor edge or when some
of the addresses are ineligible. Define :math:`r_j=a_j+b_j` and take
a positive integer :math:`D` divisible by each positive :math:`r_j`.
Let :math:`w_j=D/r_j` when :math:`r_j>0` and :math:`w_j=D+1` otherwise.

.. math::
    :label: rf-profile-tile-cover

    \begin{split}
      &\exists p\in\mathbb Z^3:\quad
        |p_j-m_j|\le a_j,\quad |p_j-q_j|\le b_j\quad(\text{all }j)\\
      &\quad\iff |m_j-q_j|\le r_j\quad(\text{all }j)
        \iff \max_j w_j|m_j-q_j| < D+\tfrac12,\\
      E'_t &= E_t\cup\{s:\text{some active }q\text{ of }s
                            \text{ meets tile }t\}.
    \end{split}

Interval intersection on one axis means that each lower end is no
larger than the opposite upper end. Their larger lower end is itself
an integer witness. Take the Cartesian product. Multiplication by
:math:`w_j` preserves the closed endpoint when the radius is positive
and excludes every nonzero displacement when it is zero. Integer
coordinates permit the open half-unit guard in an exact maximum-norm
query. Check that the scaled coordinates and their differences are
exactly representable in binary64. The set union over the old
source list :math:`E_t` and the new hits uses the pair (tile, source)
as key, with the crossing sign part of the source. It neither drops
an old pair nor multiplies a repeated hit. Give every eligible address
in the tile a visit from each new group. Regroup addresses, retaining
all the old visits as well. This must precede the common denominator
and cross terms of :eq:`rf-profile-address`.

For every eligible address with :math:`W_s=1` its own frame and
detector indices witness the first line. Hence :math:`H=J=0` in
:eq:`rf-profile-support-audit` **at that anchor**, even if another
group already visited the address. No intensity cutoff is needed.
A finite-window replay must still apply :math:`W_s` to the actual
address. In an unwindowed fit one can instead hold the union fixed,
retaining the excess :math:`B` at the anchor. Neither comparison
guarantees coverage at another lattice. At the final state repeat the
intersection test, add any new pairs, and refit if the lists change
until the inclusion and stationarity checks both pass. On finite
frames, a fixed finite set of populations, indices and signs gives
only finitely many distinct additions. This proves termination of
strict list growth, conditional on completing each solve. It gives
no guarantee of convergence of any one solve. The parameters and
measurements have not changed. Check the joint rank again on the
completed lists with :eq:`rf-profile-shared-rank`.

When a formerly isolated address becomes shared, its old source
list must survive the move. For the indexed search keep the same
tile centres, margins and pole search. Take the maximum first to
last frame span for padding over **all** tiles of this row, including
the empty ones. This dominates the maximum on each old subset by
set inclusion. Use the same rule for previously unassigned cells
with their wider angular search.

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_tile_cover``
(intervals, endpoint weights and idempotent union),
``test_profile_tile_cover_code`` (direct address enumeration).
**Code:** ``anri.refine._profile._window_hits`` and
``anri.refine._profile._include_tiles``.

**A certificate with shared measurements.** Suppose every
:math:`\matr B_j` is positive definite at the candidate. Let
:math:`\matr D_j^2=\operatorname{diag}\matr H_{jj}` with positive
:math:`\matr D_j` and write :math:`\bar A_j=\matr D_j^{-1}\matr A_j\matr D_j^{-1}`
for any of these blocks. The corresponding diagonal scaling of the full
normal gives :math:`\matr C`. Then

.. math::
    :label: rf-profile-shared-rank

    \begin{split}
    \min_j\lambda_{\min}(\bar B_j)
       &\le\lambda_{\min}(\matr C)
        \le\min_j\lambda_{\min}(\bar H_{jj}),\\
    \sum_j\vec b_j^T\matr P_j^{-1}\vec b_j
       &\le\vec b^T\matr H^{-1}\vec b
        \le\sum_j\vec b_j^T\matr B_j^{-1}\vec b_j .
    \end{split}

Minimise the scaled quadratic form over unit vectors. Restricting to
a single block for the upper bound selects the corresponding principal
matrix. Completing the square gives
:math:`\vec b^T\matr A^{-1}\vec b=\max_v
(2\vec b^T\vec v-\vec v^T\matr A\vec v)`, which reverses the order.
The rightmost bound still holds for a gain restricted by feasibility,
since a maximum over a subset cannot increase. No independence of the
scores on separate components is required. In particular these bounds
allow a full-rank and stationarity check without assembling all cross
products. Report an interval as a bound, never as an exact eigenvalue.
If a separated block is singular, the lower test is inconclusive, since
a shared cell can supply its missing information. This proves neither
global uniqueness nor the correctness of a chosen profile.

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_shared_rank``
(block restrictions, diagonal scaling and inverse variational formula).

**A joint direction without storing all cross products.** Write
:math:`\matr A=\bigoplus_j\matr H_{jj}` and :math:`r=\max_p m_p`.
This is the principal block of the **joint** sensitivity in each
component. In particular it includes the derivative of the shared
light divided by the total, and uses the joint curvature of the cell.
Each weight in :math:`\matr P` is at most :math:`r` times the
corresponding weight of :math:`\matr A`. At a resolved interior point
let :math:`\vec p=\matr A^{-1}\vec b`. For a common step across all
components, the model then satisfies

.. math::
    :label: rf-profile-precondition

    \begin{split}
    \matr B &\preceq\matr H\preceq\matr P\preceq r\matr A,\\
    2t\vec b^T\vec p-t^2\vec p^T\matr H\vec p
      &\ge t(2-rt)\vec b^T\vec p,\qquad
    \frac{\vec b^T\vec p}{r}\le
       \vec b^T\matr H^{-1}\vec b
       \le\sum_j\vec b_j^T\matr B_j^{-1}\vec b_j .
    \end{split}

Substitute :math:`\matr A\vec p=\vec b` and use
:eq:`rf-profile-overlap`. The lower bound follows at :math:`t=1/r`
by maximising over all steps. The upper bound is
:eq:`rf-profile-shared-rank`. The undamped step on :math:`\matr A`
is only a proposal. Halving from one eventually gives the required
decrease for the quadratic. Check the actual objective and all
constraints at every trial. A feasible starting point on a face
requires a feasible direction, so the interior algorithm must stop
and report that case. No interior lower bound on gain applies there.

For the secant version of this comparison, substitute
:math:`\matr A^{-1}=\bigoplus_j\matr H_{jj}^{-1}` for the initial
inverse of :eq:`rf-secant`. The two scans still operate on the **whole**
displacements and score differences. In particular a pair can introduce
off-diagonal inverse entries. Its positive-form proof still holds.
When using :eq:`rf-profile-scale`, substitute :math:`\matr A` in its
norm too. The denominator in the scale is the sum of the quadratic
forms of the blocks, and the numerator is a single dot product over
all columns. Apply one scale. Trial shortening may use
:eq:`rf-profile-shorter` on the total cost, using the full score in
the directional derivative. Recompute the rank and upper certificate at every accepted
point. A small step in the approximate inverse is insufficient.

To evaluate the bounds, let :math:`\matr D_j^2=\operatorname{diag}
\matr H_{jj}` and separately diagonalise :math:`\bar B_j` and
:math:`\bar H_{jj}` as defined above. Apply the same diagonal on both
sides of **both** inverses. The lower bound on the smallest joint
eigenvalue is compared with the largest block eigenvalue of
:math:`r\bar A` times the total number of columns and machine epsilon.
Fail closed if that sufficient rank check is inconclusive.

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_precondition``
(majorisation and model gain), ``tests/theory/test_refine_profile.py::test_profile_precondition_code``
(joint diagonal, principal inverses and certificate),
``tests/theory/test_refine_iteration.py::test_secant_code``
(whole-vector updates from a direct sum).

**Code:** :func:`anri.refine._profile._principal`,
:func:`anri.refine._iterate._secant`.

**Comparing numerical bounds at equality.** A principal block can
attain the smallest eigenvalue of the full correlation matrix. Two
rounded spectra need not respect the order at a shared endpoint.
For a real symmetric matrix :math:`C`, let :math:`Q` be the square
array of computed eigenvectors and :math:`L` their diagonal array
of reported eigenvalues. On a small verification problem measure

.. math::
    :label: rf-profile-endpoint

    e=\|Q^TQ-I\|_F<1,\quad
    R=CQ-QL,\quad
    \big|\lambda_{\min}(C)-\min_j L_{jj}\big|
    \le \frac{\|R\|_F}{\sqrt{1-e}} .

The same bound holds at the upper end. For any vector :math:`v`,
Cauchy--Schwarz on the entries of :math:`vv^T` gives
:math:`\|Qv\|^2\ge(1-e)\|v\|^2`. Since
:math:`\|QQ^T-I\|_F=\|Q^TQ-I\|_F` by cyclic permutation under
the trace, the same is true of :math:`Q^T`. For a unit eigenvector
:math:`Cv=\lambda v`,
:math:`R^Tv=(\lambda I-L)Q^Tv`. Taking norms puts a reported
value within the stated bound of :math:`\lambda`. Conversely,
expanding :math:`(C-L_{jj}I)Q_{:j}=R_{:j}` in an exact orthonormal
eigenbasis puts a true eigenvalue equally close to each reported
one. Apply both inclusions at each endpoint.

In the direct check use the independently assembled correlation
matrix for the full residual and its exact principal slices for
the block residuals, including any discrepancy in forming those
blocks. The difference between the two reported minima can then
exceed the corresponding exact difference by at most the sum of
the two bounds. Report both residuals and the discrepancy. Compute
the residuals with extended precision where available. This
diagnoses the numerical comparison. It does not change the rank
or stopping threshold, and the residual calculations themselves
are subject to rounding.

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_endpoint``
(Gram errors, projected residuals and the two norm bounds).

**A direct interval from the assembled matrix.** The previous
residual check needs a whole basis of eigenvectors. For a large
disk one can instead check the smallest eigenvalue of the
**stored**, real symmetric correlation matrix :math:`C` of
dimension :math:`n`. Let :math:`s\ge0`, let :math:`L` be any
real square matrix, and :math:`v` any nonzero vector. In practice
try a Cholesky factor of :math:`C-sI` and a few solves with that
factor for the test vector. Define
:math:`\|B\|_{\max}=\max_{ij}|B_{ij}|`. No accuracy assumption
on the returned factor or the test vector is required.

.. math::
    :label: rf-profile-shift-check

    \begin{split}
       R &= L L^T+sI-C,\quad M=\|C\|_{\max},\quad r=\|R\|_{\max},\\
       s-nr&\le\lambda_{\min}(C)\le
              {v^TCv\over v^Tv},\qquad \|C\|_2\le nM,\\
       \sum_j L_{ij}^2&=C_{ii}-s+R_{ii}\le M-s+r .
    \end{split}

For arbitrary :math:`x`, write
:math:`x^TCx=\|L^Tx\|^2+s\|x\|^2-x^TRx`.
Bound the absolute quadratic in :math:`R` by
:math:`r(\sum_i|x_i|)^2\le nr\|x\|^2`. Apply the same argument
to :math:`C` and use the minimum over unit vectors.

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_shift_check``
(quadratic bounds and diagonal identity).

**Allowing for the operations of the check.** Use binary64
multiplication and addition rounded to nearest, including fused
multiply-add if used. Compute each residual entry directly,
:math:`p=v^T(Cv)` as two products, and :math:`q=v^Tv`. Require
each product to sum its ordinary terms, with at most :math:`n`
roundings on each term's path including its multiplication.
Do not use a reduced precision product. Use hats for the
computed quantities, including the measured maximum
:math:`\hat r=\|\hat R\|_{\max}`. Let
:math:`u=2^{-53}` and :math:`\gamma_k=ku/(1-ku)`.
For the following bound use :math:`1\le n\le2^{16}`,
:math:`1=\|v\|_\infty` and
:math:`\max(M,\|L\|_{\max},s)\le2^{16}`. Allow an absolute
remainder :math:`\eta=2^{-800}` for tiny terms.

.. math::
    :label: rf-profile-shift-rounding

    \begin{split}
       r &\le B =
          {\hat r+2\gamma_{n+2} M+\eta\over1-\gamma_{n+2}},\\
       s-nB&\le \lambda_{\min}(C) \le
          {\max(\hat p,0)(1+\gamma_n+\eta)\over\hat q}
            + n M \gamma_{2n}+\eta,\qquad \hat q>0 .
    \end{split}

Each path through a sum multiplies a term by at most :math:`k`
rounding factors. For :math:`ku<1` the lower product is at least
:math:`1-ku` by induction and the upper is at most
:math:`1/(1-ku)` by the same induction. The residual uses at
most two more additions. Cauchy--Schwarz and the diagonal identity
bound the sum of absolute products for a row pair by
:math:`M-s+r`. The two remaining terms have sum of magnitudes at
most :math:`s+M`. Thus
:math:`r\le\hat r+\gamma_{n+2}(2M+r)+\eta`. For the two products
in the numerator the absolute sum before rounding is at most
:math:`M(\sum_i|v_i|)^2\le n M q`. Also
:math:`\hat q\le(1+\gamma_n)q+\eta` and :math:`q\ge1`.
Combining these inequalities gives the upper bound. Evaluate the
scalar endpoints with outward rounding or exact rational arithmetic.

For clarity about the absolute remainder, any subnormal input,
intermediate or result rounded or flushed to zero contributes at
most :math:`2^{-1022}` locally. With the stated caps all partial
sums have magnitude below :math:`2^{70}` even for the double
product. An absolute error from one operation can encounter at
most two further multiplications by inputs, or one multiplication
by a partial sum for a perturbed outer vector entry. Bounding
the amplification by :math:`2^{80}` includes the rounding
factors. Expanding one reported scalar into its terms has fewer
than :math:`2^{40}` input occurrences and arithmetic operations
even with repeated reads and the double product. Their combined
bound is smaller than :math:`\eta`. Use an ordinary sum or a
partition of the same terms with no duplicated products. The
bounds concern the stored matrix and do not account for error
in building its entries or uncertainty of the physical model.

**Anri's rule:** Report the interval as such. A factorisation
failure alone is inconclusive. Require a positive certified
lower endpoint above the rank threshold using an upper bound on
the greatest eigenvalue. No factor from the shifted comparison
enters the fit or its covariance.

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_shift_check``
(quadratic bounds, diagonal identity, rounding factors and scalar
endpoints). This is an independent matrix diagnostic.

**Whole-frame covariance of a joint disk.** The principal blocks
alone cannot propagate uncertainty through detector intersections.
For an interior solution with the rank certificate above, form the
other blocks once. Let :math:`\mathcal P` denote the restored cells
(including the supplement) and :math:`s` index the sources of one
population group :math:`j` at an address :math:`p`. Use the same
:math:`\mu_p` and :math:`w_p` from the **total** light on every visit.
Partition :math:`\mathcal P` into disjoint sets :math:`T` of
addresses, in any common order for all groups. Write :math:`A_{Tj}`
for a matrix whose rows are

.. math::
    :label: rf-profile-full-frame

    \begin{split}
       (A_{Tj})_{p,:} &=
          \sum_{s\in(p,j)}\sqrt{w_p}\,\frac{\nabla_jY_{ps}^T}{\mu_p},
          \qquad
       H_{ij}=\sum_T A_{Ti}^T A_{Tj}\quad(i\ne j),\\
       D^2&=\operatorname{diag}(H),\qquad D^{-1}HD^{-1}=LL^T,\\
       X_r&=D^{-1}L^{-T}L^{-1}D^{-1}b_r,\qquad
       b^TH^{-1}b=\|L^{-1}D^{-1}b\|^2 .
    \end{split}

Here :math:`D` is positive diagonal, :math:`L` lower triangular
with positive diagonal. A row is zero for an absent group, or for
zero total light with zero score and zero sensitivity. A dark recorded
count remains a failure. The first identity follows by expanding the
sum of outer products in :eq:`rf-profile-rank`: no exclusive cell
contributes to a cross block. A common permutation cancels between
the two factors. Summing **all** derivatives at the same population
and address keeps cross terms even within a visit. Storage may omit
rows of exact zeros. Take the full diagonal blocks of
:eq:`rf-profile-precondition`, without replacing them by the
exclusive blocks. Positive definiteness gives Cholesky pivots of
positive sign by minimising the full quadratic over the eliminated
coordinates. Multiplication by :math:`H` proves the response.

Identify a frame by its acquisition row and its position in that
row's sorted angles. Restore this identity **before** combining
score arrays, because compressed frame indices in two masks can
denote different frames. Include exclusive cells, intersections
and the supplement, using :eq:`rf-profile-address`. Accumulate
:math:`b_r` in the corresponding parameter columns, apply the
two triangular solves, and use :math:`X_r` as the perturbation
for :eq:`rf-profile-row` and :eq:`rf-profile-contrast-score`.
For the spread comparison, uncertainty of a rotation covariance
is part of this joint response, even though its differential is
zero in the final polar readout. Use the full solve as a check of
the bounds on the joint decrement. For the spectrum check, copy the
lower triangle to its transpose, retaining the diagonal once. Both
triangular and spectral solvers then use the same symmetric matrix.
Evaluate **all** eigenvalues of :math:`\matr C` and compare the
first with :eq:`rf-profile-shared-rank`. Their sum equals the
parameter count by invariance of the trace under the orthogonal
diagonalisation and the unit diagonal. A Cholesky pivot is not an
eigenvalue. The dense factor is a diagnostic
for a finite simulation and requires quadratic storage in the
parameter count.

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_full_frame``
(total derivative, permutations, pivots, inverse and decrement),
``tests/theory/test_refine_profile.py::test_profile_full_frame_code``
(repeated addresses, constant columns, scales and triangular solves).

**Code:** :func:`anri.refine._profile._weighted`,
:func:`anri.refine._profile._columns`, :func:`anri.refine._profile._factor`,
:func:`anri.refine._profile._response`.
The covariance estimate and its comparison with simulated errors
are validation diagnostics.

**Applying the factor in blocks.** The factor and the right hand
sides of :eq:`rf-profile-full-frame` need not fit together on
the accelerator. Use the same normal, including *all* its cross
blocks. Write :math:`B` for any batch of frame scores as columns
(or the summed score for the decrement). Partition the parameter
indices into successive ranges and use these same ranges for both
axes of :math:`L`. With :math:`Q=D^{-1}B`, compute

.. math::
    :label: rf-profile-panels

    \begin{split}
       L_{ii}Y_i &= Q_i-\sum_{j<i}L_{ij}Y_j
                    \qquad (i\ \text{increasing}),\\
       L_{ii}^T Z_i &= Y_i-\sum_{j>i}L_{ji}^TZ_j
                    \qquad (i\ \text{decreasing}),\\
       X &= D^{-1}Z,\qquad HX=B.
    \end{split}

Subscript :math:`i` on a right hand side denotes rows. Each
diagonal block of the triangular factor is triangular with
positive diagonal, so each solve is unique. The first recursion
is the block row of :math:`LY=Q` with all preceding terms moved
to the right. The second follows from :math:`L^TZ=Y` in reverse
order. Substitution gives :math:`HX=DLL^TZ=DQ=B`. In particular
one can stream individual blocks of a factor held on the host.
Only rows already solved are used and independent columns can be
batched in any order. If zero rows pad a frame list, their
response columns are zero and leave the sum of outer products
unchanged. This is the same full solve in exact arithmetic.

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_panels``
(block substitution from the two triangular systems, including a
zero score), ``tests/theory/test_refine_profile.py::test_profile_panels_code``
(comparison with an exact inverse in physical units).

**Code:** :func:`anri.refine._profile._panel_response`.

**A sharp population is a boundary case.** A covariance must be positive semidefinite.
A line search that merely refuses negative eigenvalues can stall against that boundary,
even though other parameters still have large feasible steps. Project the **joint
quadratic**, including changes to the other parameters. No change to a population's spread
is forced by its neighbours. Let :math:`\mathcal K` be the product of the cones of symmetric
positive semidefinite matrices, written as vectors in the metric order, with off-diagonal
entries multiplied by :math:`\sqrt 2`. This makes the dot product the matrix trace product.
Write :math:`\matr R\vec x` for these entries, optionally multiplying each *whole* matrix
by a positive numerical scale. At full joint rank and positive intensities set
:math:`\vec u=\matr N^{-1}\vec b`, :math:`\vec t=\matr R(\vec x+\vec u)`,
:math:`\matr A=\matr R\matr N^{-1}\matr R^T`, :math:`\matr G=\matr A^{-1}`.
For a proposed admissible :math:`\vec z`, put :math:`\vec l=\matr G(\vec z-\vec t)`.
Completing the square in the full problem gives

.. math::
    :label: rf-profile-cone

    \begin{aligned}
    q(\vec p)&=\tfrac12\vec p^T\matr N\vec p-\vec b^T\vec p,\qquad
    \vec p(\vec z)=\vec u+\matr N^{-1}\matr R^T\vec l,\quad
    \matr R(\vec x+\vec p(\vec z))=\vec z,\\
    q(\vec p(\vec z))&=-\tfrac12\vec b^T\vec u+
         \tfrac12(\vec z-\vec t)^T\matr G(\vec z-\vec t),\\
    0\le q(\vec p(\vec z))-q_*&\le
    \vec y^T\vec z+\tfrac12(\vec l-\vec y)^T\matr A(\vec l-\vec y)=g
    \qquad(\vec z,\vec y\in\mathcal K).
    \end{aligned}

Any other step reaching the same :math:`\vec z` differs by :math:`\vec v\in\ker\matr R`.
Its additional cost is :math:`\vec v^T\matr N\vec v/2` since
:math:`\matr N\vec p-\vec b=\matr R^T\vec l`. For any admissible target the product with
:math:`\vec y` is nonnegative, by writing both matrices as sums of outer products.
Subtract this product from the reduced objective and minimise the resulting quadratic
without constraints. This gives a lower bound, whose difference from the proposed value
is :math:`g`. At the minimum :math:`\vec l\in\mathcal K` and :math:`\vec l^T\vec z=0`:
rank-one positive perturbations test the first condition, and scaling the target up
and down tests the second. Conversely these conditions give zero gap with :math:`\vec y=\vec l`.
Here :math:`q_*` constrains covariances only. Positive intensities and proper lattice
matrices must also hold at the accepted point. A zero-intensity population has no
identifiable deformation.

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_cone`` (elimination, gap and
stationarity), ``tests/theory/test_refine_profile.py::test_profile_cone_code`` (coupled stationary solution).

**Code:** :func:`anri.refine._profile._cone`.

To find the minimum, use Euclidean projection :math:`\Pi` onto :math:`\mathcal K`.
In the eigenbasis of the input, dropping off-diagonal elements preserves feasibility and
reduces squared distance. The nearest diagonal matrix retains each nonnegative eigenvalue
and sets negative ones to zero. This applies only to physical covariances. The full data
normal retains every mode. The optimality conditions above are equivalent to a fixed point
of the following map. With :math:`a,b` the extreme eigenvalues of :math:`\matr G`,

.. math::
    :label: rf-profile-projection

    T(\vec z)=\Pi\left(\vec z-\frac{2}{a+b}\matr G(\vec z-\vec t)\right),\qquad
    \|T(\vec z)-T(\vec z')\|\le\frac{b-a}{b+a}\|\vec z-\vec z'\|,\qquad
    -2q(\vec p)\le -2q_*\le -2q(\vec p)+2g.

Indeed projection on a closed convex set satisfies
:math:`(\vec v-\Pi\vec v)^T(\vec w-\Pi\vec v)\le0` for every feasible :math:`\vec w`
by varying along their segment. Exchange the two projected points and add the inequalities.
Cauchy-Schwarz proves nonexpansiveness. In the eigenbasis of :math:`\matr G` each linear
factor of the step has modulus at most :math:`(b-a)/(b+a)`. Use
:math:`\vec y=\Pi\vec l` for the bound. The upper endpoint tests convergence in the
feasible tangent problem, with the same tolerance squared as for the unconstrained
decrement. A zero endpoint implies stationarity because every feasible descent direction
would decrease :math:`q` on a short segment. A step without sufficient decrease or without a
resolved inner bound is a failure. Record the unrestricted decrement too. At a boundary
the unconstrained covariance approximation of :eq:`rf-profile-frames` is inapplicable.

For numerical scaling choose the inverse square root of the mean diagonal of each unscaled
six-by-six block of :math:`\matr A`. The scale preserves the cone. Construct trial spreads
as convex combinations with the feasible target. Use this constrained step if a spread
is already on the boundary or a full secant step would leave the cone. Use the gap test
of :eq:`rf-profile-work` with at most 2048 projections. Reaching the iteration budget
without its certificate fails the fit. Use the absolute value of
the computed trace product in the bound. Count a spread eigenvalue within 16 machine
epsilons times its matrix spectral norm of zero as on the boundary, allowing for rounding
in the two three-by-three products reconstructing a projected covariance and in its
eigendecomposition. This is a numerical classification. The exact-arithmetic bounds above
do not include eigensolver roundoff.

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_projection`` (matrix scaling,
projection and contraction), ``tests/theory/test_refine_profile.py::test_profile_cone_code``
(coupled stationary solution at a rank-deficient spread).

**Code:** :func:`anri.refine._profile._cone`.

**Certifying a step far from convergence.** The tangent model changes after every accepted
step. Requiring a fixed absolute accuracy on that intermediate quadratic can use the entire
projection budget even for a decrease known to very high relative accuracy. Put
:math:`D=-2q(\vec p(\vec z))`, :math:`D_*=-2q_*` and
:math:`U=\max(0,D)+2g`. Then

.. math::
    :label: rf-profile-work

    \begin{aligned}
    D&=\vec b^T\vec u-\vec l^T(\vec z-\vec t),\qquad D\le D_*\le U,\\
    0< U,\quad 18g\le U&\Longrightarrow
       D\ge\tfrac89 U\ge\tfrac89 D_*,\qquad
       \vec b^T\vec p=\tfrac12(D+\vec p^T\matr N\vec p)>0.
    \end{aligned}

The first line follows from :eq:`rf-profile-cone`. Under the second line's conditions,
:math:`\max(0,D)=U-2g\ge8U/9>0`. Thus a relative gap can certify a descent direction
before the model is updated. Require :math:`g\le\max(\tau^2/16,U/18)`, where
:math:`\tau` is the requested convergence tolerance. If the absolute term wins and
:math:`U>\tau^2`, then :math:`D>7\tau^2/8`, also a descent direction.
Use the first line to stop inner work at :math:`g\le\max(\tau^2/16,D/32)`, leaving
a factor of two for the relative test. Recompute the final bound with the full step
in the original quadratic. The line search still requires sufficient decrease in the
nonlinear objective. Convergence still requires :math:`U\le\tau^2`, which necessarily
uses the absolute gap test. Failure to resolve the gap is reported separately.

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_work`` (gain and
relative certificate), ``tests/theory/test_refine_profile.py::test_profile_cone_code``
(coupled gain). The iteration's decisions are checked as software.

**Weak spread directions.** The rate in :eq:`rf-profile-projection` can be slow for
unequal intensities. Use the same projection with an accelerated search point. Write
:math:`f(\vec z)=(\vec z-\vec t)^T\matr G(\vec z-\vec t)/2` and let :math:`\vec z_*`
minimise it over the cone. Start at :math:`\vec z=\vec v=\Pi\vec t`. With
:math:`\alpha=\sqrt{a/b}` define

.. math::
    :label: rf-profile-accelerate

    \begin{aligned}
    \vec u&=(\vec z+\alpha\vec v)/(1+\alpha),\quad
    \vec z^+=\Pi(\vec u-\nabla f(\vec u)/b),\quad \vec r=b(\vec u-\vec z^+),\\
    \vec v^+&=(1-\alpha)\vec v+\alpha(\vec u-\vec r/a),\\
    E(\vec z,\vec v)&=f(\vec z)-f(\vec z_*)+\tfrac a2\|\vec v-\vec z_*\|^2,\quad
    E(\vec z^+,\vec v^+)\le(1-\alpha)E(\vec z,\vec v).
    \end{aligned}

**Proof:** ``tests/theory/test_refine_profile.py::test_profile_accelerate`` (projection
inequality and potential), ``tests/theory/test_refine_profile.py::test_profile_accelerate_code``
(projected update at a boundary).

**Code:** :func:`anri.refine._profile._accelerate`.

For any admissible :math:`\vec w`, expand about :math:`\vec u`. Bound the quadratic
remainder for :math:`\vec w` below using :math:`a`, and for :math:`\vec z^+` above
using :math:`b`. The projection inequality gives
:math:`(\nabla f(\vec u)-\vec r)^T(\vec w-\vec z^+)\ge0`. Thus

.. math::

    f(\vec w)-f(\vec z^+) \ge \vec r^T(\vec w-\vec u)+
    \|\vec r\|^2/(2b)+a\|\vec w-\vec u\|^2/2.

Add this for :math:`\vec w=\vec z,\vec z_*` with weights :math:`1-\alpha,\alpha`.
After expanding the two squares in the energy difference, the terms in :math:`\vec r`
cancel and the excess over the claimed upper bound is at most
:math:`-a(1-\alpha)(\|\vec z-\vec u\|^2+\alpha\|\vec v-\vec u\|^2)/2`. Only
:math:`\vec z` needs to be feasible. The actual stopping test still uses the computable
gap of :eq:`rf-profile-cone`. This acceleration changes neither the feasible set nor
the certificate.

Cells with no data
------------------

On cells that were never measured (the gaps between modules, masked pixels, the area beyond the detector's edges, the
frames beyond the scan), the data are missing, not zero, and so is the light that fell there. This is not censoring.
A censored cell was measured and said "below the cut"; an unmeasured one says nothing. A window that vanishes on the
whole unmeasured area :math:`U` (as a set of positions, not only of cell centres) makes the mask invisible:

.. math::
    :label: rf-mask

    \phi = 0 \text{ on } U \ \Rightarrow\
    \sum_{p \notin U} r_p\,\phi_p f_p = \sum_p r_p\,\phi_p f_p, \qquad
    \operatorname{E}\Big[\sum_{p \notin U} \frac{r_p\,\phi_p f_p}{(LP)_p}\Big]
    = \sum_{k'} |F_h|^2 A_{k'h}\int\chi f\, d\mu_{k'} - (\text{the cut and the group rule}).

A photon that lands in :math:`U` is lost, and has weight 0 in the model; any other lands in a measured cell. So the
statistic is the window's on a detector without gaps, exactly, and :eq:`rf-window` holds as written. A masked pixel is
never kept, so near :math:`U` the group rule removes more (:eq:`rec-animal` with :math:`a_q = 0`). The window therefore
vanishes also within the rule's reach of :math:`U`, :math:`m - 1` pixels (:eq:`rec-reach`). A spot that straddles a gap
keeps the information of its measured part. The light in the gap costs information, never accuracy, and no spot is
dropped.

**Definition:** the masked window; the two sums agree term by term, and every photon's weight is :math:`\phi` at
where it lands.

The window fades to zero before each edge of :math:`U`, over its own width :math:`W`, so the fade adds no number to
choose. The fade is one fixed curve, the step

.. math::
    :label: rf-fade

    S(z) = 10z^3 - 15z^4 + 6z^5 \ \text{on } [0, 1], \qquad
    S^{(k)}(0) = S^{(k)}(1) = 0\ \ (k = 1, 2), \qquad
    \|S'\| = \tfrac{15}{8}, \quad \|S''\| = \tfrac{10}{\sqrt{3}} = 5.77,

extended by 0 below and 1 above, twice continuously differentiable, as a first-order expansion needs. Let :math:`B` be
1 on an interval (the masked cells, grown by the group rule's reach) and fall to 0 through :math:`S` over :math:`W` on
either side. Then each masked rectangle (a gap, a masked pixel, the detector's edge; in omega, the scan's ends)
contributes the factor :math:`1 - B_s(s)\,B_f(f)`, which is 0 on it and 1 beyond the fade. Rectangles closer than
:math:`2W` are first merged into one, so that at most one factor fades at any point. The window is :math:`\phi` times
the factors. At a rectangle's corner the factor's gradient is at most :math:`\sqrt{2}\|S'\|/W` and its second
directional derivative :math:`(\|S''\| + \|S'\|^2)/W^2`. So the product rule bounds the faded window's second
derivative by :math:`C/W^2`, with :math:`C = \|\phi''\|W^2 + 2\|\phi'\|W\cdot\sqrt{2}\|S'\| + \|S''\| + \|S'\|^2 =
13.5` (9.05 along an edge), the constant of :eq:`rf-window-width`.

**Proof:** ``tests/theory/test_refiner.py::test_fade`` (the end values and derivatives; their largest values; the
corner's derivatives; the product rule's constants).

A hard box cannot do this. It is an indicator, and a box meeting :math:`U` loses whatever its population put there, by
its shape (:eq:`rf-forced`). In a likelihood with a model of every cell's light, such as the indexer's, unmeasured
cells simply drop out (:doc:`indexing`, :eq:`idx-coverage`).

Shared pixels (:eq:`rec-shared`) are not corrected for yet: their outputs are cells like any other. Where it matters,
on about 1 % of the pixels, the cut can remove more light from them, their binning bound is that of a cell two pixels
wide (:eq:`rf-alias-wide`), and their noise is correlated.

One linear solve, and its split
-------------------------------

**Boxes from the indexer are complete at once.** The regions depend on where the spots are, and so on
:math:`\vec{Y}`. Iterating them is unnecessary if the first boxes already hold the light. The indexer's orientation
is within a rotation :math:`|\vec{\delta}| \le e` of a population's mean (:doc:`localsearch` gives :math:`e` per
level). A rotation moves a spot by :math:`\Delta\omega = \vec{j}_\omega\cdot\vec{\delta}` and :math:`\Delta\eta =
\vec{j}_\eta\cdot\vec{\delta}` (:eq:`dif-rotation-motion`). A strain moves the spot in two ways. It turns
:math:`\vec{g}`, by an angle :math:`\varepsilon_t`, which acts as a rotation and adds to :math:`e`. And it changes
:math:`|\vec{g}|` at a fixed direction, by a fraction :math:`\varepsilon_g`. That changes the Bragg angle, and so the
omega at which the same direction diffracts. For :math:`\vec{g}` at its diffraction, the implicit function theorem on
the Ewald condition (:eq:`dif-ewald`) gives, to first order,

.. math::
    :label: rf-box-strain

    \Delta\omega = -\varepsilon_g\frac{\tan\theta}{\sin\eta}, \qquad
    \Delta\eta = -\varepsilon_g\tan^2\theta\cot\eta, \qquad
    \Delta 2\theta = 2\varepsilon_g\tan\theta, \qquad
    \varepsilon_t^2 + \varepsilon_g^2 = |\varepsilon\hat{\vec{g}}|^2 \le \|\varepsilon\|^2 .

The last holds because :math:`\varepsilon\hat{\vec{g}}` splits into its part along :math:`\hat{\vec{g}}` (the stretch)
and across it (the turn).

**Proof:** ``tests/theory/test_refiner.py::test_box_strain``

So, by Cauchy-Schwarz, for a rotation :math:`|\vec{\delta}| \le e` and a strain of operator
norm at most :math:`\varepsilon_{\max}`,

.. math::
    :label: rf-box-margin

    |\Delta\omega| \le \frac{e + \varepsilon_{\max}\sec\theta}{|\sin\eta|}, \qquad
    |\Delta\eta| \le e J + \varepsilon_{\max}\sqrt{J^2 + \tan^4\theta\cot^2\eta}, \qquad
    |\Delta 2\theta| \le 2\varepsilon_{\max}\tan\theta, \qquad
    J = \sqrt{1 + \frac{\tan^2\theta}{\sin^2\eta}},

each rotation term attained for :math:`\vec{\delta}` along its :math:`\vec{j}`. The strain's terms are first order in
:math:`\varepsilon_{\max}`. The stretch's omega term, :math:`\varepsilon_{\max}\tan\theta/|\sin\eta|`, is as large as
the turn's times :math:`\tan\theta`. An earlier version of this page left it out, which made the boxes too small. A
box whose half-widths exceed these margins plus the light's own extent :math:`t` holds all of the population's light
within :math:`t` of its true centre, wherever that is.

**Proof:** ``tests/theory/test_refiner.py::test_box_margin`` (the lengths of :math:`\vec{j}`; Cauchy-Schwarz as
:math:`|\vec{j}|^2|\vec{\delta}|^2 - (\vec{j}\cdot\vec{\delta})^2 = |\vec{j}\times\vec{\delta}|^2`; Bragg's law
differentiated), ``tests/theory/test_refiner.py::test_box_strain`` (the Ewald condition's implicit derivatives, in
the convention that reproduces :eq:`dif-rotation-motion`; the split of :math:`\varepsilon\hat{\vec{g}}`; the
combined bounds).

To all orders, along the rotation :math:`\exp(t[\vec{\delta}]_\times)`, :math:`t \in [0, 1]`, the spot moves at
:eq:`dif-rotation-motion`'s rates evaluated where it is. With :math:`s_0 = |\sin\eta|` at the start and :math:`s_*`
the larger root of :math:`s = s_0 - e(1 + \tan\theta/s)`, :math:`|\sin\eta|` stays above :math:`s_*` along the
whole path. At a first touch it would be at least :math:`s_0 - e\sqrt{1 + \tan^2\theta/s_*^2} > s_*`. So, exactly,

.. math::
    :label: rf-box-margin-exact

    |\Delta\omega| \le \frac{e}{s_*} = \frac{e}{s_0} + \frac{e^2(s_0 + \tan\theta)}{s_0^3} + O(e^3), \qquad
    |\Delta\eta| \le e\sqrt{1 + \frac{\tan^2\theta}{s_*^2}};
    \qquad
    \sin\angle\big((\matr{I} + \varepsilon)\vec{u}, \vec{u}\big) \le \frac{\|\varepsilon\|}{1 - \|\varepsilon\|},
    \quad \frac{|(\matr{I} + \varepsilon)\vec{u}|}{|\vec{u}|} \in [1 - \|\varepsilon\|, 1 + \|\varepsilon\|],

for real :math:`s_*` (:math:`(s_0 - e)^2 \ge 4e\tan\theta`). These margins hold for rotations of any size.
Reflections too close to the axis for a real :math:`s_*` are left out. A strain, of operator norm
:math:`\|\varepsilon\|`, turns :math:`\vec{g}` by the angle on the right (since :math:`(\matr{I} +
\varepsilon)\vec{u}\times\vec{u} = \varepsilon\vec{u}\times\vec{u}`), which adds to :math:`e`, and changes
:math:`|\vec{g}|` within the factors given. This bounds :math:`2\theta` exactly through Bragg's law. The stretch's
omega and :math:`\eta` terms (:eq:`rf-box-strain`) are added to first order. Their second order, relative
:math:`\varepsilon_{\max} \lesssim 10^{-2}` of themselves, is not bounded here.

**Proof:** ``tests/theory/test_refiner.py::test_box_margin_exact`` (the root and its expansion; :math:`\sqrt{1 +
T^2/s^2} < 1 + T/s`; the strain's cross product).

So the regions are fixed once, from the indexer's populations. The estimand is the light within these fixed boxes,
a fixed linear functional of the light, and :eq:`rf-linear` is one linear system, solved once. The price is box size:
the omega margin grows as :math:`1/|\sin\eta|`, and with it the cut's bound (:eq:`rf-cut-bound`). This is a second
reason, beyond :eq:`dif-rotation-motion`'s smearing, for leaving out reflections near the rotation axis.

**What is determined per population.** Write a population's first moment absolutely, :math:`\matr{Z}_k = \int
\matr{F}\matr{U}_k\matr{B}\, d\mu_k`, so that it adds :math:`\matr{Z}_k\vec{h}` to every region it is in, whatever
its reference orientation. Two populations of one voxel in the same region of a row then have columns that differ
only by their beam weights :math:`a_{bk}`, :math:`a_{bk'}`, taken at their own mean omegas (A3). Those differ by the
beam's slope times the omegas' difference, the same small term that :eq:`rf-beam-taylor` bounds as a misfit. A
separation drawn from it would rest on the beam profile's derivative, the model detail that :eq:`rf-discrete` warns
of, and it is not reported as determined. To that order the columns are equal, and only :math:`\matr{Z}_k +
\matr{Z}_{k'}` is seen. Their difference is seen only in the rows where they are in
different regions, through :math:`(\matr{Z}_k - \matr{Z}_{k'})\vec{h}` for those reflections, and

.. math::
    :label: rf-identify

    \matr{Z} = [\matr{Z}\vec{h}_1, \matr{Z}\vec{h}_2, \matr{Z}\vec{h}_3]\,\matr{H}^{-1}
    \ \text{if } \det\matr{H} \ne 0, \qquad
    (\matr{Z} + \vec{v}\vec{n}^T)\vec{h} = \matr{Z}\vec{h}\ \ \forall \vec{h} \perp \vec{n}.

The difference of two populations' first moments is therefore determined if and only if the reflections that
separate them span three dimensions. Their metrics' difference needs reflections whose :math:`\vec{h}\vec{h}^T` span
the symmetric matrices, six at least (100, 010, 001, 110, 101, 011 do; any five of them do not). Otherwise the two
are one population as far as the data can tell. The refiner reports their sum, with its spread, as AGENTS.md asks.
This is decided from the regions alone, before any fit.

**Proof:** ``tests/theory/test_refiner.py::test_identify_populations``

**The split, for the first moments.** :math:`\matr{Z}` maps Miller indices to the sample frame, so its columns are
not sample directions. With a reference :math:`\matr{U}_0\matr{B}` for a merged domain, :math:`\matr{M} =
\matr{Z}(\matr{U}_0\matr{B})^{-1}` is the domain's first moment of :math:`\matr{F}\matr{U}_k\matr{U}_0^{-1}`, a map of
the sample frame to itself, and :math:`\matr{Z}\vec{h} = \matr{M}\vec{g}_0` with :math:`\vec{g}_0 =
\matr{U}_0\matr{B}\vec{h}`. Within the domain, the field :math:`\matr{M}(\vec{x})` (zero outside the domain
:math:`\Omega`, whose other populations sit in other regions) is seen by its Fourier slices. At an in-plane
:math:`\vec{k}`, with :math:`\hat{\vec{\xi}} = \hat{\vec{z}}\times\hat{\vec{k}}`, each row :math:`i` of
:math:`\hat{\matr{M}}` has the in-plane columns :math:`(\hat M_{ix}, \hat M_{iy})`. These split as

.. math::
    :label: rf-split

    \hat{\vec{k}}\hat{\vec{k}}^T + \hat{\vec{\xi}}\hat{\vec{\xi}}^T = \matr{I}_2, \qquad
    |\vec{k}|\,\hat{\vec{\xi}}\cdot(\hat M_{ix}, \hat M_{iy}) = k_x\hat M_{iy} - k_y\hat M_{ix}
    = -i\,\widehat{(\operatorname{curl}\matr{M})}_{iz}, \qquad
    L^2(\Omega)^2 = \nabla H^1(\Omega) \oplus \{\vec{w} : \nabla\cdot\vec{w} = 0,\ \vec{w}\cdot\vec{n}|_{\partial\Omega} = 0\}.

The weak part is each row's solenoidal in-plane field, and the seen part its gradient. The third column
:math:`\matr{M}\hat{\vec{z}}` and the mean are seen whole. On the domain, the two parts are the Helmholtz
decomposition: the seen part is :math:`\nabla\phi_i`, with :math:`\phi_i` from the Neumann problem
:math:`\Delta\phi_i = \nabla\cdot\vec{v}_i` in :math:`\Omega`, :math:`\partial_n\phi_i = \vec{v}_i\cdot\vec{n}` on
its boundary. Orthogonality is :math:`\nabla\cdot(\phi\vec{w}) = \nabla\phi\cdot\vec{w} + \phi\nabla\cdot\vec{w}` and
the divergence theorem. It is three scalar Poisson problems per domain: sparse, local, and computable at any scale.

**Proof:** ``tests/theory/test_refiner.py::test_split_first_moments``

A domain :math:`\Omega` exists only where the same populations share regions in every reflection. In a strongly
deformed sample, which populations merge changes from reflection to reflection, and no such :math:`\Omega` exists:
the split is then not defined by this construction. The estimate does not need it, since it is per voxel either way
(the solve, below). Only the split's diagnostics and its use for conditioning (:eq:`rf-cost`) need a domain.

The curl of :math:`\matr{M}`'s rows is not the dislocation density. To first order :math:`\matr{M} - V\matr{I} = V
\matr{\beta}^* = -V\matr{\beta}^T` (per unit volume :math:`V`), and with :math:`\matr{\beta} = \varepsilon +
[\vec{w}]_\times`,

.. math::
    :label: rf-curl-reciprocal

    \epsilon_{jkl}\,\partial_k\beta^*_{il} = \alpha_{ij} - 2\,\epsilon_{jkl}\,\partial_k\varepsilon_{il},

the Nye tensor less twice the curl of the strain. So the weak (solenoidal) parts hold the dislocation density and
strain gradients together. Which entries the dislocations fix is :eq:`lim-weak-parts`: in :math:`\matr{M}`, the
solenoidal part of row :math:`z` (:math:`\beta_{\xi z}`, :math:`\alpha_{\xi\xi}`) and the entry
:math:`\hat{\vec{\xi}}^T\hat{\matr{M}}\hat{\vec{\xi}}` of the in-plane rows' solenoidal parts (:math:`\varepsilon_{\xi\xi}`,
:math:`\alpha_{\xi z}`), while the solenoidal parts of rows :math:`x` and :math:`y` along :math:`\hat{\vec{k}}`
(:math:`\hat{\vec{k}}^T\hat{\matr{M}}\hat{\vec{\xi}} = -\hat\beta_{\xi k}`) are fixed by none.

**Proof:** ``tests/theory/test_refiner.py::test_curl_reciprocal`` (fields :math:`\varepsilon(\vec{x})`,
:math:`\vec{w}(\vec{x})`, by differentiation).

**The split, for the metric and the spreads.** :math:`|\vec{g}|^2` sees :math:`\vec{g}_0^T\matr{C}\vec{g}_0`
(:eq:`rf-weak-any`). The out-of-plane parts follow the same pattern: :math:`C_{zz}` is seen whole, and the vector
:math:`(C_{xz}, C_{yz})` splits as in :eq:`rf-split`, its solenoidal part seen through :math:`s`. The in-plane block
splits in the orthonormal basis :math:`\hat{\vec{k}}\hat{\vec{k}}^T`, :math:`(\hat{\vec{k}}\hat{\vec{\xi}}^T +
\hat{\vec{\xi}}\hat{\vec{k}}^T)/\sqrt{2}`, :math:`\hat{\vec{\xi}}\hat{\vec{\xi}}^T`, seen through :math:`s^0`,
:math:`s^1`, :math:`s^2`, and

.. math::
    :label: rf-split-metric

    |\vec{k}|^2\,\hat{\vec{\xi}}^T\hat{\matr{C}}\hat{\vec{\xi}} = k_y^2\hat C_{xx} + k_x^2\hat C_{yy} - 2k_xk_y\hat C_{xy}
    = -\widehat{(\operatorname{inc}\matr{C})}_{zz},

Saint-Venant's incompatibility. The doubly weak part is the field's incompatibility: zero for a compatible field
:math:`\operatorname{sym}\nabla\vec{u}`, and all of an Airy field :math:`(\psi_{yy}, \psi_{xx}, -\psi_{xy})`. The seen
part is the Hessians :math:`\nabla\nabla\phi`, which have only a :math:`\hat{\vec{k}}\hat{\vec{k}}^T` part. The second
moments :math:`\matr{Y}^{(2)}[\vec{g}_0, \vec{g}_0]` carry the same weights, so a population's spread splits the same
way: its weak parts are the spread of :math:`\matr{F}\hat{\vec{\xi}}`. These are the spreads that ran away in earlier
refiners.

**Proof:** ``tests/theory/test_refiner.py::test_split_metric``

**The solve.** In each merged domain the in-plane columns of :math:`\matr{M}` are written as :math:`\nabla\phi_i +
\vec{w}_i`, with the third column, the mean, and the populations of separated light as they are. This is an invertible
change of variables (:eq:`rf-split-grid`: the seen part and its complement span every field), so the least-squares
estimate in it is the per-voxel estimate exactly: it couples no voxels. It separates the weak part for its error bars
and for the iteration's conditioning (:eq:`rf-cost`). One estimate follows:

- :math:`\vec{w}_i` fitted with everything else, per voxel, reported with its covariance and flagged as seen only
  through :math:`\sin\theta` (or as not determined where its bias bound or error bar exceeds the precision sought).
  The same split applies to the metric and the spreads, with the Hessian in place of the gradient; there the doubly
  weak part is the strain's incompatibility (:eq:`rf-split-metric`), the same entry as :math:`\varepsilon_{\xi\xi}`
  above.

What the split does not remove is the beam's own weak family. A seen component at frequency :math:`\vec{k}` is
attenuated by the beam's transfer :math:`T(\vec{k})` (:eq:`lim-transfer`), so its noise and bias are amplified by
:math:`1/T`, by more than 4 at periods below 1.6 beam FWHM
(``tests/theory/test_refiner.py::test_beam_quarter_period``). That is the map's resolution. It is reported as a
resolution, through each voxel's error bar, never filtered: filtering would couple voxels.

**The split on the voxel grid.** On a grid the split needs no boundary conditions of its own. Let :math:`\matr{D}` be
the discrete gradient (for the first moments' in-plane columns) or the discrete Hessian (for the metric's in-plane
block), restricted to the domain's voxels, with its gauge removed: a constant for the gradient, an affine function
for the Hessian. Then :math:`\matr{D}` has full column rank, and

.. math::
    :label: rf-split-grid

    \matr{P} = \matr{D}(\matr{D}^T\matr{D})^{-1}\matr{D}^T, \qquad
    \matr{P} = \matr{P}^T = \matr{P}^2, \qquad \matr{P}\matr{D} = \matr{D}

is the orthogonal projector onto the seen fields; the weak part is :math:`(\matr{I} - \matr{P})`. The normal equations
:math:`\matr{D}^T\matr{D}\vec{\phi} = \matr{D}^T\vec{v}` carry the boundary conditions implicitly (in the continuum
limit: Neumann for the gradient; for the Hessian, those of a free plate edge, :eq:`rf-plate`). They are sparse,
symmetric and positive definite: conjugate gradients per domain. Their conditioning grows with the domain. They are
a discrete Laplacian and bilaplacian, whose symbols :math:`|\vec{k}|^2` and :math:`|\vec{k}|^4` span factors of about
:math:`(n/2)^2` and :math:`(n/2)^4` on a domain :math:`n` voxels wide (as in :eq:`rf-cost`). So unpreconditioned
conjugate gradients need of order :math:`n` and :math:`n^2` steps (:eq:`rf-cg`), and domains of hundreds of voxels
need a multigrid or Fourier preconditioner, not derived here. In one dimension every field is a gradient and nothing
is weak, as the slice argument says.

**Proof:** ``tests/theory/test_refiner.py::test_discrete_projector``

**The continuum limit.** The projections are least-squares problems, and their natural boundary conditions follow by
integrating the first variation by parts. For the gradient, :math:`\min \tfrac{1}{2}\int_\Omega |\nabla\phi -
\vec{v}|^2` gives Neumann's problem (:eq:`rf-split`). For the Hessian, with :math:`\matr{M} = \nabla\nabla\phi -
\matr{C}`, :math:`n` the boundary's normal, :math:`s` its arc length and :math:`Q_n = (\partial_i M_{ij}) n_j`,

.. math::
    :label: rf-plate

    \matr{M} : \nabla\nabla\psi = \partial_i(M_{ij}\partial_j\psi) - \partial_j\big((\partial_i M_{ij})\psi\big)
    + (\partial_i\partial_j M_{ij})\psi
    \ \Rightarrow\
    \partial_i\partial_j M_{ij} = 0 \text{ in } \Omega, \qquad
    M_{nn} = 0, \quad Q_n + \partial_s M_{nt} = 0 \text{ on } \partial\Omega,

with :math:`M_{nt}` continuous at corners. Inside, it is the biharmonic :math:`\Delta^2\phi = \partial_i\partial_j
C_{ij}`. On the boundary the normal moment and Kirchhoff's effective shear vanish: a free plate edge. The boundary
term :math:`n_i M_{ij}\partial_j\psi - (\partial_i M_{ij}) n_j\psi` becomes :math:`M_{nn}\partial_n\psi - (Q_n +
\partial_s M_{nt})\psi` after the tangential derivative is moved off :math:`\psi`, a total derivative along the
boundary. Then :math:`\psi` and :math:`\partial_n\psi` are free there.

**Proof:** ``tests/theory/test_refiner.py::test_free_plate_edge`` (the pointwise identity; the boundary term on an
edge, up to that total derivative).

The level :math:`s_{\min}`
--------------------------

Whitened by the noise covariance, a unit data pattern :math:`\vec{u}_i` has noise of variance
:math:`\vec{u}_i^T\vec{u}_i = 1`. Its bias, with each misfit component bounded by :math:`\bar\Delta_j`
(:eq:`rf-linear`), is at most :math:`\sum_j |u_{ij}|\bar\Delta_j` by the triangle inequality. So the estimate along
:math:`\vec{v}_i` errs, at :math:`z` standard deviations, by at most :math:`(z + \sum_j |u_{ij}|\bar\Delta_j)/s_i`, and

.. math::
    :label: rf-smin

    \vec{v}_i \text{ determined} \iff s_i \ge s_{\min,i} = \frac{z + \sum_j |u_{ij}|\bar\Delta_j}{\epsilon},
    \qquad
    \frac{s_{\text{weak}}^2}{s_{\text{seen}}^2} = \frac{\sum_h s_h^2 a_h^2}{\sum_h a_h^2},

with :math:`\epsilon` the precision the map must reach. A weak column's coefficient in reflection :math:`h` is
:math:`s_h a_h`, where the seen column's is :math:`a_h`. So its gain relative to the seen one is the rms of the
reflections' :math:`s_h \sim \sin\theta_h`, weighted by how much each reflection sees.

**Proof:** ``tests/theory/test_refiner.py::test_smin``

The level is per direction and comes from the bounds of :eq:`rf-cut-bound`, :eq:`rf-group` and
:eq:`rf-alias-bound`, not from a choice. Where the bias bound is small, the noise sets it, and where the bias bound is
large it sets it. Only :math:`\epsilon` and :math:`z` are choices: the precision sought, and the confidence. The level
says which combinations the map determines; it removes none of them from the estimate (no truncation, above).

What the bias bound costs
-------------------------

A reported number is a linear combination of the statistics, :math:`\hat{x}_i = \sum_j c_j T_j` (:math:`\vec{c}` the
row :math:`i` of :math:`\matr{A}`). Its bias bound is :math:`B_i = \sum_j |c_j|\bar\Delta_j`, and, for independent
statistics of sd :math:`\sigma_j`, its noise is :math:`\sigma_i = (\sum_j c_j^2\sigma_j^2)^{1/2}`. Biases add with
their signs at worst aligned, noise in quadrature. With every statistic's bound a fixed multiple of its noise,
:math:`\bar\Delta_j = \rho\,\sigma_j`,

.. math::
    :label: rf-bias-neff

    \frac{B_i}{\sigma_i} = \rho\sqrt{n_{\text{eff}}}, \qquad
    n_{\text{eff}} = \frac{\big(\sum_j |c_j|\sigma_j\big)^2}{\sum_j c_j^2\sigma_j^2}, \qquad
    1 \le n_{\text{eff}} \le n,

by Cauchy-Schwarz over the :math:`n` statistics it uses, with :math:`n_{\text{eff}} = n` when every
:math:`|c_j|\sigma_j` is equal. A voxel's estimate draws on every region its rays reach, at least one per reflection,
and a voxel seen equally in :math:`M` regions has :math:`n_{\text{eff}} = M`. The cut's bound equals the noise at 8600
photons per region (:eq:`rf-cut-bound`, :math:`\rho = 1`). Such a voxel in :math:`M = 300` regions then has a bias bound
17 times its error bar. Since :math:`\rho \propto N^{-1/2}`, the two meet only at :math:`M` times the photons,
:math:`2.6 \times 10^6` per region. :eq:`rf-smin`'s sum :math:`\sum_j |u_{ij}|\bar\Delta_j` is the same kind of
sum: a unit pattern spread evenly over :math:`n` entries has :math:`\sum_j |u_{ij}| = \sqrt{n}`. So a pattern spread
over a whole map's regions is marked not determined unless :math:`s_i \ge \sqrt{n}\,\bar\Delta/\epsilon`. These
are worst cases over the sign of every term. Where the signs vary, the bias is far below the bound, but no
shape-free argument says by how much.

**Proof:** ``tests/theory/test_refiner.py::test_bias_neff`` (Cauchy-Schwarz and its equality; the numbers).

**What can be computed.** :math:`B_i` needs the whole row :math:`i` of :math:`\matr{A}`: one solve of the normal
equations per reported number. For 3000 × 3000 voxels and 16 numbers each, that is :math:`1.4 \times 10^8` solves,
which is not feasible. The block-sandwich variances can be computed. With independent signs :math:`z_b = \pm 1`, one
per block, and :math:`\vec{w}_b = \matr{A}_{:b}\vec{e}_b`,

.. math::
    :label: rf-probe

    \operatorname{E}\Big[\Big(\sum_b z_b w_{bi}\Big)^2\Big] = \sum_b w_{bi}^2, \qquad
    \operatorname{Var}\Big[\Big(\sum_b z_b w_{bi}\Big)^2\Big] = 2\Big(\sum_b w_{bi}^2\Big)^2 - 2\sum_b w_{bi}^4
    \le 2\Big(\sum_b w_{bi}^2\Big)^2,

so :math:`n_p` solves, one per probe :math:`\matr{A}\sum_b z_b\vec{e}_b`, give every voxel's sandwich variance at
once, to a relative sd of at most :math:`\sqrt{2/n_p}`. The same probes with :math:`z_j\bar\Delta_j` in place of the
residuals give :math:`\sum_j A_{ij}^2\bar\Delta_j^2`: the bias the terms would give if their signs were independent.
That is a scale, not a bound. The exact bound can then be computed only for chosen functionals (region means, a sample
of voxels), at one solve each. Which ones is the maintainer's choice.

**Proof:** ``tests/theory/test_refiner.py::test_sign_probes`` (three blocks: the expectation and variance over the eight
sign patterns; the bound).

**Probes of the cells.** The block sandwich needs each block's residual, so a model of every (row, frame) block. The
moments' model has none: a soft box's statistic sums its frames, and how a population's light divides between frames
is its shape in omega, which the moments do not hold. Blocks the model can predict, connected components of
overlapping windows in a row, are too few: on the undeformed phantom 12 823 of them for 20 112 unknowns, where the
sandwich's leverage term dominates. The covariance the statistics actually have, :eq:`rf-box-cov`'s
:math:`\matr{\Sigma} = \matr{F}\matr{C}\matr{F}^T`, can be probed instead, cell by cell. Read the cells with the
values :math:`\zeta_p = z_p\sqrt{r_p}`, with signs :math:`z_p = \pm 1` independent of each other and of the data:

.. math::
    :label: rf-probe-cells

    \operatorname{E}_z\big[\matr{A}\matr{F}\vec{\zeta}\,(\matr{A}\matr{F}\vec{\zeta})^T\big]
    = \matr{A}\matr{F}\operatorname{diag}(\vec{r})\matr{F}^T\matr{A}^T, \qquad
    \operatorname{E}\big[\operatorname{diag}(\vec{r})\big] = \operatorname{diag}\big(\operatorname{E}[\vec{r}]\big)
    = \matr{C} \quad \text{(independent Poisson cells, no cut)},

so the mean of :math:`n_p` probes' squared estimates is the estimate's covariance under :math:`\matr{C}`, every pair
of windows that shares cells included, which the weights in use leave out. The relative sd of each variance is
:math:`\sqrt{2/n_p}` at most, as for :eq:`rf-probe`, plus the plug-in's own noise. One probe is one reading of the
cells and one solve. With the cut, :math:`\operatorname{Var}(r_p) - \operatorname{E}[r_p]` follows from
:eq:`rec-expected` and vanishes for cells far above it, and the covariances of neighbours (:eq:`rec-cov-pair`), left
out, are non-negative (:eq:`rf-harris`): the variances err small for the counts. It is a model of the noise, unlike
the residual sandwich, and the residual's own test of it is :math:`\chi^2` (:eq:`rf-linear`). On the undeformed
phantom (widen 2, the truth's start) the binomial split of the counts, which needs no model of the estimate, gives
the noise one draw per voxel. **Measured:** with 100 probes, the rms of (split noise / probe sd) over the voxels is
1.02-1.15 per component (1.09 for :math:`\matr{F}`, 1.12 for the metric; the weights' own sd were about 7 times too
small), and 0.8% of the ratios exceed 3. Against the truth the rms of (error / probe sd) is 1.02-1.41 (1.21, 1.16): the
excess over the noise, largest in the xy components, is the remainder's bias.

**Proof:** ``tests/theory/test_refiner.py::test_probe_cells`` (the sign expectation over the patterns of three cells,
symbolic; the Poisson plug-in's expectation).

With a monitor the matrix :math:`\matr{F}` already contains the per-cell factor
:math:`m_p=M_{\text{ref}}/M_j` of :eq:`rf-statistic`. Equivalently feed the reading routine
:math:`m_p\zeta_p = z_p(m_p r_p)/\sqrt{r_p}` for a positive raw count and zero otherwise.
The raw count stays attached to the reading.

**Code:** :func:`anri.refine.solve.cell_probes`. It is a sampled statistic, so it has no level-2 check; it is checked
against the binomial split above.

Histograms
----------

The moments keep a few numbers per region. The arc's profile, how its light is spread along the ring and in omega,
carries each voxel's whole orientation distribution: its populations, not only their mean and spread (AGENTS.md).
The same linearity holds for it. For any bin :math:`B` of cells (in rotation space, along the arc), the expected
recorded sum over :math:`B`, each cell divided by its :math:`LP`, is

.. math::
    :label: rf-hist

    \sum_k |F_h|^2 A_{kh} \int w_{bk}\big(\bar\omega_{kh} + \delta(\matr{F})\big)\, K_B(\matr{F})\, d\mu_k(\matr{F}),

with :math:`K_B(\matr{F})` the probability that a photon of a sub-volume :math:`\matr{F}` is counted in :math:`B`
(:eq:`rf-beam-exact` with :math:`f = 1`): linear in each population's distribution, for any bins. The beam's weight
stays inside the integral: a bin narrow in omega is lit at the omega of its own light. The moments are linear functionals of the finest histogram,
the cells themselves. So the histogram keeps everything the moments keep and more. Its tomography is the indexer's
linear model (:eq:`idx-linear`) with the exact kernel and the bounds of this page, at bins as fine as the kernel
allows.

**Proof:** ``tests/theory/test_refiner.py::test_histogram_linear``

The kernel's shape is the instrument's: the point spread (trusted, (A5)), the bandwidth and the beam's divergence
(A4). Those last two are known only roughly. Bins much wider than the instrument need only its variance
:math:`\sigma^2`. A photon at distance :math:`d` from its bin's edge leaves the bin only if the instrument moves it by
at least :math:`d`, so for any instrument shape

.. math::
    :label: rf-bin-edge

    |K_B(\matr{F}) - \mathbb{1}_B(\matr{F}\vec{g}_0)| \le \frac{\sigma^2}{d^2}.

**Proof:** ``tests/theory/test_refiner.py::test_bin_edge`` (:math:`\mathbb{1}(|e| \ge d) \le |e|^2/d^2`).

Light within a few :math:`\sigma` of a bin's edge is the bins' misfit, bounded like the box's tails. Bins of a few
instrument widths are the finest that need no instrument shape. Finer bins need the instrument's kernel, as
deconvolution does. The weak combinations are the same for histograms (:eq:`rf-weak-any`): bins resolve a voxel's
populations, not what single-axis data cannot see.

Two more bounds
---------------

**The mean rotation at large spreads.** The fit gives :math:`\int\matr{F}` exactly at any spread. Its polar factor is
the rotations' chordal mean [Moakher2002]_ (:eq:`pop-mean`) only if strain does not enter. Write :math:`\matr{F} =
\matr{R}(\matr{I} + \varepsilon)`. The polar factor :math:`\matr{Q}` of :math:`\matr{M} = \matr{Q}\matr{S}` moves,
to first order in a change :math:`d\matr{M}`, by :math:`\matr{Q}\matr{\Omega}`, with

.. math::
    :label: rf-polar

    \matr{S}\matr{\Omega} + \matr{\Omega}\matr{S} = \matr{Q}^T d\matr{M} - d\matr{M}^T\matr{Q}, \qquad
    \Omega_{ij} = \frac{W_{ij}}{s_i + s_j}\ (\matr{S} \text{ diagonal}), \qquad
    \operatorname{skew}\operatorname{E}[\matr{R}\varepsilon] = \operatorname{skew}\operatorname{E}\big[[\vec{d}]_\times\varepsilon\big]
    \ (\matr{R} = \matr{I} + [\vec{d}]_\times).

A symmetric strain does not turn the mean. Only the correlation of a sub-volume's rotation :math:`\vec{d}` with its
strain does, and :math:`|\matr{\Omega}| \lesssim |\operatorname{E}[[\vec{d}]_\times\varepsilon]|`: a spread of
:math:`10^{-2}` rad fully correlated with a strain spread of :math:`10^{-3}` turns it by :math:`10^{-5}`. Elastic
bending is fully correlated (:doc:`limits`), so this is the case to bound.

**Proof:** ``tests/theory/test_refiner.py::test_polar_mean``

**Light that is not the population's.** Diffuse scattering about a Bragg point (thermal, from dislocation walls) is
part of the light no spot model is trusted with. Its variance can grow without bound with the box (one-phonon
scattering falls as :math:`1/|\vec{q}|^2`), so :eq:`ref-tail` does not bound it. Two properties do, with no model of
its shape. Light centrosymmetric about the Bragg point adds nothing to a first moment over a box symmetric about that
point (:eq:`ref-symmetric`). A box off centre by :math:`\delta` differs from the centred one by slabs of width
:math:`\delta` at its faces, and for any light :math:`\rho` along an axis

.. math::
    :label: rf-shift

    \int_{-t+\delta}^{t+\delta} x\rho\, dx - \int_{-t}^{t} x\rho\, dx
    = \int_{t}^{t+\delta} x\rho\, dx - \int_{-t}^{-t+\delta} x\rho\, dx,
    \qquad |\cdot| \le (t + \delta)\,\rho(\text{slabs}).

The box's centre is the indexer's prediction, within the margin of :eq:`rf-box-margin`. So such light biases a centred
first moment by at most the box's half-width times the light in the slabs at its faces. That light is in the data:
the recorded light of the faces' cells, plus at most :math:`\kappa_c` per cell (:eq:`rf-cut-bound`). Second moments
are another matter: any light in the box adds its own second moment, and nothing tells it from the population's
spread. A spread read from second moments is therefore an upper bound on the population's own, including whatever
diffuse light the box holds.

**Proof:** ``tests/theory/test_refiner.py::test_box_shift``

**Boxes that follow arcs.** A population's box in a reflection is a set of directions of :math:`\vec{g}`, not a
rectangle in :math:`(s, f, \omega)`. A rotation :math:`\exp([\vec{d}]_\times)` turns :math:`\hat{\vec{g}}` by
:math:`\vec{d}\times\hat{\vec{g}} = -[\hat{\vec{g}}]_\times\vec{d}` to first order. A linear map :math:`\matr{L}` takes
the ellipsoid :math:`\vec{d}^T\matr{S}^{-1}\vec{d} \le k^2` onto the ellipse :math:`\vec{y}^T(\matr{L}\matr{S}\matr{L}^T)^{-1}\vec{y}
\le k^2`: both have the support function :math:`k\sqrt{\vec{w}^T\matr{L}\matr{S}\matr{L}^T\vec{w}}`. So a population
whose rotations lie within :math:`k` of its mean, in the metric of its spread :math:`\matr{S}`, has its light's
directions within

.. math::
    :label: rf-arc-box

    \vec{y}^T\left([\hat{\vec{g}}]_\times\matr{S}[\hat{\vec{g}}]_\times^T\right)^{+}\vec{y} \le k^2, \qquad
    \left|\tfrac{1}{2}\vec{d}_\perp(\vec{d}\cdot\hat{\vec{g}})\right| \le \tfrac{1}{4}|\vec{d}|^2,

in the tangent plane at the mean :math:`\hat{\vec{g}}`. The ellipse is its first-order image (:math:`^{+}` the
pseudo-inverse in the plane). The second term bounds the second order, the arc's curvature, by which the box must be
widened. The box is that ellipse, widened by the indexer's error :math:`e` (:eq:`rf-box-margin`) and by the curvature
term, crossed with the :math:`2\theta` interval, and mapped to the cells whose :math:`\hat{\vec{g}}_p` fall in it.

**Proof:** ``tests/theory/test_refiner.py::test_arc_box`` (the image's covariance; the support function attained
and, by Cauchy-Schwarz in the metric :math:`\matr{S}`, not exceeded; the second-order term).

Most bananas need no such box. A banana on the detector is the sum, in each frame, of the spots of every voxel the
beam lights along its ray over the frame's omega range. Their slightly different orientations (dislocation cells, a
random walk of misorientation) spread it along the arc. After the indexer it is many populations with small spreads. Their region is
the union of their small boxes, and it follows the arc by construction. Only a single population with a large
anisotropic spread (bending about one axis, AGENTS.md) needs the ellipse. Its :math:`\matr{S}` comes from the
indexer, since boxes are fixed once (:eq:`rf-box-margin`).

Runout
------

The TDXRD stage moves the sample across the beam by up to about 1 µm, periodically in omega. A voxel at
:math:`(x, y)` is then in the beam at :math:`\text{dty} = y_0 - (x\sin\omega + y\cos\omega) + r(\omega)`
(:eq:`dif-dty`). Two facts decide what can be done with :math:`r`:

.. math::
    :label: rf-runout

    \text{translation by } (s_x, s_y):\ \Delta\text{dty} = -(s_x\sin\omega + s_y\cos\omega), \qquad
    \text{dty}(\omega + \pi) - \big(2y_0 - \text{dty}(\omega)\big) = r(\omega) + r(\omega + \pi).

The runout's first harmonic is exactly a translation of the whole sample, so it moves the map's origin and is not
a measurement: nothing needs it. Friedel pairs (:mod:`anri.index.axis`) see :math:`r(\omega) + r(\omega + \pi)`,
which holds its mean (:math:`y_0`) and its even harmonics, and none of its odd ones. So the second harmonic, a
stage's ellipticity, is measured by the pairs the indexer already fits. The odd harmonics from the third up are not
seen by the pairs. They enter :math:`\matr{G}` as a function of omega common to every voxel, a few global unknowns,
bilinear with :math:`\vec{Y}`. They are fitted by alternating with the linear solve, or bounded, and centring
(:eq:`rf-centre`) limits what they do to the deformation.

**Proof:** ``tests/theory/test_refiner.py::test_runout_harmonics`` (harmonics 1-4).

The odd harmonics from the third up are determined by the populations themselves. A population's counts against dty,
at the omega of each of its reflections, are the projection of its voxels. Their centroid is :math:`y_0 -
(\bar{x}\sin\omega + \bar{y}\cos\omega) + r(\omega)`, with :math:`(\bar{x}, \bar{y})` the centre of its light: a
constant and a first harmonic from the population, plus the runout shared by all. Over a full turn the harmonics are
orthogonal. So the runout's harmonics from the second up are fixed by the populations' centroid curves, less their
own first harmonics, once each population's reflections fall at enough distinct omegas (:math:`2n + 1` for
harmonics up to :math:`n`). Fitting them by alternating with the linear solve never raises the misfit. Near the
solution it contracts the error, per sweep, by the squared cosine of the angle between the runout's data pattern and
the map's:

.. math::
    :label: rf-runout-fit

    \text{centroid}(\omega) = y_0 - \bar{x}\sin\omega - \bar{y}\cos\omega + r(\omega), \qquad
    r - r_* \ \to\ \frac{(\vec{a}\cdot\vec{b})^2}{|\vec{a}|^2|\vec{b}|^2}\,(r - r_*) \ \text{per sweep}.

It stalls (cosine 1) only on a pattern the map can make itself, the first harmonic, which is fixed as the map's origin
instead.

**Proof:** ``tests/theory/test_refiner.py::test_runout_identifiable`` (the centroid; the harmonics' orthogonality),
``tests/theory/test_refiner.py::test_alternation_rate`` (one column per block).

Reflections at the ends of the omega range are complete only if their box lies within the scanned range. One whose
box (:eq:`rf-box-margin`) reaches past an end is left out: (A3) needs the whole rotation through the reflection.

Histograms and moments together
-------------------------------

The two statistics combine without a new model. Partition each reflection's directions into bins a few instrument
widths wide (:eq:`rf-bin-edge`), and take within each bin the counts and moments of :eq:`rf-statistic`. Then each
(population, bin) pair contributes, linearly (:eq:`rf-hist`),

.. math::
    :label: rf-bin-moments

    \sum_k |F_h|^2 A_{kh} \int_{\matr{F}\vec{g}_0 \in B} w_{bk}\big(\bar\omega_{kh} + \delta(\matr{F})\big)\,
    f(\matr{F}\vec{g}_0)\, d\mu_k(\matr{F}) + O\!\left(\frac{\sigma^2}{d^2}\right)\sup|f|,

the moments of the part of the population whose light falls in the bin, up to the light within reach of the bin's
edges. These bins are per reflection: the part of a population whose light falls in a bin of one reflection is not
the part that falls in a bin of another, so per-reflection bins are not common unknowns of a tomography. Common
sub-populations are cells of :math:`\matr{F}`, the same in every reflection, and each cell's light in a reflection lies in its
image widened by the instrument: a box (:eq:`rf-forced`). The bins give the profile along the arc; the moments give
each cell's mean and spread below the cell's width.

**Definition:** the combined statistic; its linearity is :eq:`rf-hist`'s and its edge term :eq:`rf-bin-edge`'s.

The populations of :doc:`populations` are such bins, grown to what the indexer resolves. Sub-populations of one voxel
whose bins are disjoint in a reflection are separated there by construction, so :eq:`rf-identify` applies to them:
they are told apart where the reflections that separate them span three dimensions. A rotation about
:math:`\vec{g}` maps a bin onto itself, so those reflections are never all of them. Along a ray, the same bin of
different voxels is merged and is a tomography. So the one linear system of :eq:`rf-linear` has a block of unknowns
per (voxel, occupied bin). How many are occupied, and so the system's size, is the indexer's to say.

Remainders
----------

Three effects were stated in size only: the per-cell :math:`LP` division (evaluated at the cell, not at the photon),
absorption's variation within a spot, and parallax. Each is now bounded.

**A weight known to a factor.** If a photon's weight is used as :math:`w e^{a}` instead of :math:`w`, with
:math:`|a| \le G r` (the log-weight's gradient :math:`G` times the distance :math:`r` between where the weight is
evaluated and where it should be), then each photon's weight is off by :math:`e^a - 1`, and

.. math::
    :label: rf-weight-bound

    |e^a - 1| \le e^{|a|} - 1 \ \Rightarrow\
    \Big|\sum_p \lambda_p (e^{a_p} - 1)(x_p - m)\Big| \le (e^{Gr} - 1)\sum_p \lambda_p |x_p - m|:

a first moment about the population's mean is off by at most :math:`e^{Gr} - 1` of the light's mean absolute
deviation, for any light. For :math:`LP`, :math:`r` is the cell's half-diagonal and :math:`G` the gradient of
:math:`\log(LP)` in pixels: with :math:`\log L = -\log\sin 2\theta - \log|\sin\eta|`, it is :math:`|\cot\eta|`
per radian of :math:`\eta` and :math:`2|\cot 2\theta|` per radian of :math:`2\theta`, times the radians a pixel
spans. For absorption, :math:`r` is the spot's angular extent and :math:`G` the derivative of :math:`\mu\ell` with
the diffracted direction. That one is known per voxel, and can enter linearly through :math:`\matr{Y}^{(2)}` instead.

**Proof:** ``tests/theory/test_refiner.py::test_weight_lemma`` (:math:`e^{-a} - 1 - (1 - e^{a}) = 2(\cosh a - 1)`).

**Parallax.** A photon from :math:`\vec{x}_v` reaching the detector at :math:`\vec{X}` is seen from the origin
turned by

.. math::
    :label: rf-parallax

    \sin\alpha = \frac{|\vec{x}_v \times \vec{X}|}{|\vec{X} - \vec{x}_v|\,|\vec{X}|}
    \le \frac{|\vec{x}_v|}{|\vec{X}| - |\vec{x}_v|},

since :math:`(\vec{X} - \vec{x}_v)\times\vec{X} = -\vec{x}_v\times\vec{X}`: :math:`5.6 \times 10^{-4}` for 100 µm at
180 mm.

**Proof:** ``tests/theory/test_refiner.py::test_parallax_angle``

The map itself is exact and simple. A photon leaving :math:`\vec{x}_v` along the unit :math:`\vec{u}` meets the
detector plane :math:`\hat{\vec{n}}\cdot\vec{X} = D` at :math:`\vec{X} = (D/\hat{\vec{n}}\cdot\vec{u})\,(\vec{u} +
\hat{\vec{n}}\times(\vec{x}_v\times\vec{u})/D)`. So the direction the origin sees is a linear map, normalised:

.. math::
    :label: rf-parallax-exact

    \Pi_v(\vec{u}) = \frac{(\matr{I} + \epsilon\matr{A})\vec{u}}{|(\matr{I} + \epsilon\matr{A})\vec{u}|}
    = \vec{u} + \epsilon\,\vec{T}(\vec{u}) + O(\epsilon^2), \quad
    \matr{A} = [\hat{\vec{n}}]_\times[\hat{\vec{e}}]_\times,\ \epsilon = \frac{|\vec{x}_v|}{D},\
    \vec{T}(\vec{u}) = (\matr{I} - \vec{u}\vec{u}^T)\matr{A}\vec{u}, \qquad
    \vec{T}(\vec{u}_0 + \vec{\delta}) = \vec{T}(\vec{u}_0) + D\vec{T}\,\vec{\delta}
    + \tfrac{1}{2}D^2\vec{T}[\vec{\delta}, \vec{\delta}] - \vec{\delta}\,(\vec{\delta}^T\matr{A}\vec{\delta}),

with :math:`\hat{\vec{e}} = \vec{x}_v/|\vec{x}_v|` and :math:`\|\matr{A}\| \le 1`. :math:`\vec{T}` is a cubic, so its
expansion ends at the written third-order term. A first-moment feature :math:`\vec{\ell}\cdot\hat{\vec{g}}`, after its
expansion to second order (with :math:`\matr{Y}^{(1)}` and :math:`\matr{Y}^{(2)}`), keeps exactly the remainder
:math:`-\epsilon|\vec{k}|\,(\vec{\ell}\cdot\vec{\delta})(\vec{\delta}^T\matr{A}\vec{\delta})`. That is at most
:math:`\epsilon|\vec{k}||\vec{\ell}||\vec{\delta}|^3`, and its mean is a third moment of the spread, zero for a
centrosymmetric one. :math:`|\hat{\vec{g}}|^2` gives the same with :math:`\vec{\ell} = -2|\vec{k}|\hat{\vec{k}}_{\text{in}}`,
because :math:`\vec{u}\cdot\vec{T}(\vec{u}) = (\vec{u}^T\matr{A}\vec{u})(1 - |\vec{u}|^2) = 0` on the sphere.
:math:`\epsilon|\vec{\delta}|^3` is :math:`3.0 \times 10^{-9}` for 100 µm at 180 mm and a 1° spread.

**Proof:** ``tests/theory/test_refiner.py::test_parallax_exact`` (the plane's intersection; the first order; the
cubic's third-order term; :math:`\vec{u}\cdot\vec{T}`; :math:`\|[\hat{\vec{n}}]_\times\| = 1`; the number).

Background
----------

Light that belongs to no population (air scatter, fluorescence, a diffuse floor) adds to every cell. Over a region,
a background :math:`b(\vec{x}) = b_0 + \vec{b}_1\cdot(\vec{x} - \vec{x}_R)` adds to the counts, first and second
moments :math:`b_0(S_0, \vec{S}_1, \matr{S}_2) + \vec{b}_1\cdot(\vec{S}_1, \matr{S}_2, S_3)`, with :math:`S_n` the
region's own moments (cells weighted by :math:`1/LP`): a linear term in :eq:`rf-linear`. Which background model is
allowed is decided by what it can mimic. In a box symmetric about its centre the odd :math:`S_n` vanish, and then

.. math::
    :label: rf-background

    \big(N,\ N\vec{m},\ N(\matr{\Sigma} + \vec{m}\vec{m}^T)\big)
    = \big(N,\ \vec{0},\ N(\matr{\Sigma} + \vec{m}\vec{m}^T)\big) + \vec{b}_1\cdot(\vec{S}_1, \matr{S}_2, S_3)
    \quad\text{at } \vec{b}_1 = N\matr{S}_2^{-1}\vec{m}, \qquad
    b_0\vec{S}_1 = \vec{0}.

A population shifted by :math:`\vec{m}` is, in all three statistics, exactly an unshifted one with a wider spread plus
a background slope. So a background slope free in each region removes that region's information on position: the
deformation. A constant background per region leaves the centred first moment alone and adds :math:`b_0\matr{S}_2` to
the second moments, where it is confounded with the spread, which is reported as an upper bound already
(:eq:`rf-shift`).

**Proof:** ``tests/theory/test_refiner.py::test_background_confound`` (a symmetric 2D box, symbolic weights).

So background is never a free slope per region. It is estimated from the cells outside every box: those boxes are
fixed by the indexer (:eq:`rf-box-margin`), so the complement is not chosen by the data and is unbiased
(:eq:`mom-select`). Its model is smooth across the detector over scales much larger than a box. At worst it varies
with omega, for a stress rig whose small-angle scattering reaches the detector at some angles. Its prediction in each
region is subtracted. A residual slope :math:`\delta\vec{b}_1` across a box then moves a centred
first moment by :math:`\matr{S}_2\,\delta\vec{b}_1/N` (:eq:`rf-background`), which enters :math:`\bar\Delta`. A
residual constant moves the counts and second moments only. Background below the cut is in the cut's bound already,
which holds per cell for any light (:eq:`rf-cut-bound`).

The cost of the solve
---------------------

One iteration applies :math:`\matr{G}` and :math:`\matr{G}^T` once each. With regions, by the factorisation into
scalar projections [Henningsson2023]_ that is :math:`2F` projections for :math:`F` moment components (16 with the
metric, 46 with the observable second moments of :eq:`rf-second-rank`), each touching every voxel once per reflection it is in. Soft boxes break that
factorisation, since a box weights each population's light by its own window; their cost is :eq:`rf-block-cost`. For example, 3000 × 3000 voxels
seen in 300 reflections each with :math:`F = 16` is :math:`8.6 \times 10^{10}` voxel-ray weights per iteration, and
:math:`1.7 \times 10^{12}` for 20.

The number of iterations follows from the condition number. For a symmetric positive definite operator with
eigenvalues in :math:`[\ell, L]`, :math:`\kappa = L/\ell`, the step :math:`2/(\ell + L)` contracts the error by
:math:`(\kappa - 1)/(\kappa + 1)` per iteration. That reaches a tolerance :math:`\tau` within :math:`(\kappa/2)\ln(1/\tau)`
iterations, since :math:`\ln\frac{\kappa - 1}{\kappa + 1} = -2\operatorname{atanh}(1/\kappa) \le -2/\kappa`. Conjugate
gradients do better. Their error after :math:`k` steps is the least :math:`\|p(\matr{A})\vec{e}_0\|_{\matr{A}}` over
polynomials of degree :math:`k` with :math:`p(0) = 1`, and the Chebyshev polynomial :math:`T_k` shifted onto
:math:`[\ell, L]` is one of them, so

.. math::
    :label: rf-cg

    \frac{\|\vec{e}_k\|_{\matr{A}}}{\|\vec{e}_0\|_{\matr{A}}} \le \frac{1}{T_k\big(\frac{\kappa + 1}{\kappa - 1}\big)}
    \le 2\left(\frac{\sqrt\kappa - 1}{\sqrt\kappa + 1}\right)^k, \qquad
    k \ge \frac{\sqrt\kappa}{2}\ln\frac{2}{\tau}\ \text{steps reach } \tau,

since :math:`|T_k| \le 1` on :math:`[-1, 1]`, :math:`T_k(x) \ge \tfrac{1}{2}(x + \sqrt{x^2 - 1})^k` for :math:`x \ge
1`, and :math:`x + \sqrt{x^2 - 1} = (\sqrt\kappa + 1)/(\sqrt\kappa - 1)` at :math:`x = (\kappa + 1)/(\kappa - 1)`.
The count goes as :math:`\sqrt\kappa`, not :math:`\kappa`.

**Proof:** ``tests/theory/test_refiner.py::test_cg_bound`` (:math:`T_k(\cos t) = \cos kt` and the closed form, for
:math:`k \le 6`; the identity at :math:`x = (\kappa + 1)/(\kappa - 1)`; the logarithm's bound; the numbers).

The ray sums' normal operator is a convolution:

.. math::
    :label: rf-cost

    \matr{R}^T\matr{R} f(\vec{x}) = \int_0^\pi\!\!\int f(\vec{x} + t\hat{\vec{\theta}})\, dt\, d\theta
    = \Big(f * \frac{1}{|\vec{z}|}\Big)(\vec{x}), \qquad
    \widehat{\tfrac{1}{|\vec{z}|}} = \frac{2\pi}{|\vec{k}|}, \qquad
    \kappa = \frac{1}{T(k_{\max})^2}\ \text{after a ramp } |\vec{k}|.

With the beam's profile on both sides it falls as :math:`T(\vec{k})^2/|\vec{k}|`. On an :math:`n`-voxel-wide grid
:math:`|\vec{k}|` spans a factor :math:`n/2` (from the grid's size to its Nyquist), so :math:`\kappa \gtrsim n/2`. A ramp preconditioner :math:`|\vec{k}|` along dty, per reflection (as in filtered
back-projection), leaves :math:`T(\vec{k})^2`. Then :math:`\kappa = 1/T(k_{\max})^2`: 5.9 when the beam's FWHM is the
dty step (the Nyquist period is 2 FWHM, :math:`T = 0.41`). Then 20 plain iterations reach :math:`\tau = 10^{-3}`, and
10 of conjugate gradients (:eq:`rf-cg`). With the FWHM two steps wide, :math:`T = 0.028` and :math:`\kappa = 1.2
\times 10^3`: 4300 plain iterations, 134 of conjugate gradients. The weak combinations, estimated in place, would
multiply :math:`\kappa` by :math:`1/\sin^2\theta` (30-530) for the first moments. For the metric's
:math:`C_{\xi\xi}`, seen through :math:`\sin^2\theta` (:eq:`rf-amplify`), they would multiply it by
:math:`1/\sin^4\theta` (890 to :math:`2.8 \times 10^5`). Solving in the split parameterisation (:eq:`rf-split-grid`) with the weak block
scaled by its gain (:eq:`rf-smin`) is a change of units, not a filter; the condition number of the scaled system is
not derived here.

**Filter:** an iteration stopped before it converges keeps the well-conditioned directions and leaves the rest near
their starting values: a spectral filter, like :eq:`rf-project`'s. The solve runs until :eq:`rf-stop`'s
:math:`\|\vec{e}\|_{\matr{A}} \le \varepsilon`, never to a fixed count chosen to stop early, and never on the residual's
norm (:eq:`rf-stop`).

**Proof:** ``tests/theory/test_refiner.py::test_richardson_bound`` (the contraction; the logarithm's bound), ``tests/theory/test_refiner.py::test_ray_normal_symbol`` (the transform; the numbers),
``tests/theory/test_refiner.py::test_cost_numbers``.

**The split as a preconditioner.** In one merged domain with a reference orientation, take an in-plane frequency
:math:`\vec{k}` and write each reflection's :math:`\vec{g}_0` in the basis :math:`(\hat{\vec{k}}, \hat{\vec{z}},
\hat{\vec{\xi}})`, :math:`\vec{q}_h = (a_h, c_h, s_h)` with :math:`s_h \propto \sin\theta_h` (:eq:`rf-weak-any`). A
row of the first moments' deviation sees :math:`a\,\matr{D}\hat{\vec{k}} + c\,\matr{D}\hat{\vec{z}} +
s\,\matr{D}\hat{\vec{\xi}}`, so the normal operator, per row and frequency, is :math:`(2\pi/|\vec{k}|)\,T^2\matr{N}` with
:math:`\matr{N} = \sum_h w_h\vec{q}_h\vec{q}_h^T` over the reflections whose rays carry :math:`\vec{k}`. Split
:math:`\matr{N}` into its seen block :math:`\matr{A}` (:math:`\hat{\vec{k}}, \hat{\vec{z}}`), the coupling
:math:`\vec{b}` and the weak :math:`C = \sum_h w_h s_h^2`, and precondition by the ramp and the blocks' inverses:

.. math::
    :label: rf-split-precond

    \matr{M} = \operatorname{diag}(\matr{A}^{-1}, C^{-1}) \ \Rightarrow\
    \operatorname{eig}(\matr{M}\matr{N}) = \{1,\ 1 \pm \rho\}, \quad
    \rho^2 = \frac{\vec{b}^T\matr{A}^{-1}\vec{b}}{C}, \quad
    \kappa = \frac{1 + \rho}{1 - \rho}; \qquad
    \matr{N} \to \matr{\Lambda}\matr{N}\matr{\Lambda},\ \matr{M} \to \matr{\Lambda}^{-1}\matr{M}\matr{\Lambda}^{-1}
    \ \Rightarrow\ \matr{M}\matr{N} \to \matr{\Lambda}^{-1}\matr{M}\matr{N}\matr{\Lambda}.

So the weak block's scale, :math:`\sin^2\theta`, drops out of the iteration: scaling the weak coordinates by any
:math:`\matr{\Lambda}` leaves :math:`\matr{M}\matr{N}` similar to itself. What remains is :math:`\rho`, the correlation
between the seen and the weak columns over the reflections carrying :math:`\vec{k}`. :math:`\rho < 1` exactly when
:math:`\matr{N}` is positive definite (its Schur complement is :math:`C(1 - \rho^2)`), the condition of
:eq:`rf-identify` at that frequency. With the ramp (:eq:`rf-cost`) the preconditioned system's condition number is at
most :math:`(1 + \rho)/((1 - \rho)\,T(k_{\max})^2)` where the domain's weights are uniform; varying weights add the
diagonal scaling's own spread. The metric's deviation splits into three blocks, seen (:math:`kk, zz, kz`), weak once
(:math:`k\xi, z\xi`, gain :math:`s`) and twice (:math:`\xi\xi`, gain :math:`s^2`); the same similarity removes both
gains, leaving the blocks' correlations. Two things are not derived here: :math:`\matr{N}` at a frequency between the
reflections' projection angles (a single orientation lights each reflection at two omegas, so :math:`\matr{N}` must be
pooled over the angles within the sampling :eq:`rf-count` requires), and the bound for the three blocks in closed
form.

**Proof:** ``tests/theory/test_refiner.py::test_split_precond`` (the characteristic polynomial of the 2 + 1 block
form; the reduction to it by :math:`\matr{A}^{-1/2}` and :math:`C^{-1/2}`; the Schur complement; the similarity under
any block-diagonal :math:`\matr{\Lambda}`, symbolic).

**A block per population.** A population's 16 unknowns, :math:`V`, :math:`\matr{D} = \matr{Y}^{(1)} - V\matr{I}` and
the metric's :math:`\matr{E}`, are measured from its own reference :math:`\vec{g}_{0j}`, and a box's first moment from
its centre :math:`\vec{c}_k`. Population :math:`j`'s light in population :math:`k`'s box gives that moment
:math:`\matr{Y}^{(1)}_j\vec{g}_{0j} - V_j\vec{c}_k = \matr{D}_j\vec{g}_{0j} + V_j(\vec{g}_{0j} - \vec{c}_k)`, times
its weight there. So :math:`V_j`'s column carries the light's offset from the box's centre: zero in its own box, and in
a neighbour's the difference of their references, a rotation of :math:`\vec{g}_{0j}` by their misorientation and
starting errors. After the box's weights, that part is :math:`r = |\vec{g}_{0j} - \vec{c}_k|/a` times the count's
(:math:`a` the light's width), up to about 5 in the cell bed's merged boxes (:eq:`rf-features`). The part of it common
to all of :math:`j`'s boxes, :math:`j`'s own starting error, is a column of :math:`\matr{D}_j` too. So :math:`V` and
:math:`\matr{D}` of one population are correlated, as are the rotation and the strain within :math:`\matr{D}` and the
features within one box. Scaling each unknown by its diagonal cannot remove a correlation: two unknowns with
correlation :math:`\rho` keep :math:`\kappa = (1 + \rho)/(1 - \rho)` after it. Precondition instead by each
population's whole block of the normal operator, :math:`\matr{A}_{\text{b}} = \operatorname{blockdiag}_p
\matr{A}_{pp}`, and write :math:`\matr{C} = \matr{A}_{\text{b}}^{-1/2}\matr{A}\matr{A}_{\text{b}}^{-1/2}`:

.. math::
    :label: rf-block-precond

    \matr{T} = \operatorname{blockdiag}_p\matr{T}_p:\
    (\matr{T}^T\matr{A}_{\text{b}}\matr{T})^{-1}\,\matr{T}^T\matr{A}\matr{T}
    = \matr{T}^{-1}(\matr{A}_{\text{b}}^{-1}\matr{A})\,\matr{T};
    \qquad
    \matr{C}_{pp} = \matr{I},\ \ \|\matr{C}_{pq}\| \le 1,\ \
    \operatorname{eig}(\matr{A}_{\text{b}}^{-1}\matr{A}) \subset \big[\lambda_{\min}(\matr{C}),\
    \max_p \textstyle\sum_q \|\matr{C}_{pq}\|\big];
    \qquad
    \det\begin{pmatrix} (x - 1)\matr{I} & -\matr{K} \\ -\matr{K}^T & (x - 1)\matr{I}\end{pmatrix}
    = \det\big((x - 1)^2\matr{I} - \matr{K}^T\matr{K}\big).

The first: any invertible change of each population's own unknowns (its units, :math:`V` mixed into :math:`\matr{D}`,
the rotation and the strain) leaves the preconditioned operator similar to itself, so the population's own scales and
correlations drop out of the iteration, as the weak block's scale does in :eq:`rf-split-precond`. Diagonal scaling has
this only for diagonal :math:`\matr{T}_p`. The second: :math:`\matr{C}` is positive semidefinite, so each principal
submatrix :math:`\left(\begin{smallmatrix}\matr{I} & \matr{K} \\ \matr{K}^T & \matr{I}\end{smallmatrix}\right)`,
:math:`\matr{K} = \matr{C}_{pq}`, is too. It is congruent to :math:`\operatorname{diag}(\matr{I}, \matr{I} -
\matr{K}^T\matr{K})`, so :math:`\|\matr{K}\| \le 1`. For an eigenvector, take :math:`p` with the largest
:math:`\|\vec{x}_p\|`: :math:`|\lambda|\,\|\vec{x}_p\| \le \sum_q \|\matr{C}_{pq}\|\,\|\vec{x}_q\| \le \sum_q
\|\matr{C}_{pq}\|\,\|\vec{x}_p\|`. So the largest eigenvalue is at most the number of populations whose light meets
:math:`p`'s in some box or row, itself included. The third: two populations alone have eigenvalues :math:`1 \pm
\sigma_i`, with :math:`\sigma_i` the singular values of :math:`\matr{C}_{pq}`, their columns' canonical correlations,
which generalises :eq:`rf-split-precond`'s :math:`1 \pm \rho`. With the ramp, :math:`\matr{M} =
\matr{A}_{\text{b}}^{-1/2}\matr{F}\matr{A}_{\text{b}}^{-1/2}` (:math:`\matr{F}` :eq:`rf-cost`'s filter on the voxel grid,
the same for every component) is symmetric positive definite by congruence, and is :math:`\matr{A}_{\text{b}}^{-1}` at
:math:`\matr{F} = \matr{I}`.

What a block leaves is the coupling between populations: through the rays they share (the tomography, which the ramp
treats) and through light they share in boxes (the :math:`\sigma_i`). A block also leaves the weak combinations
(:eq:`rf-amplify`): they depend on the frequency, through :math:`\hat{\vec{\xi}}(\vec{k})`, not on one population, so
:math:`\matr{A}_{pp}`, which pools every direction, sees them at full weight and the factors :math:`1/\sin^2\theta` and
:math:`1/\sin^4\theta` of :eq:`rf-cost` remain. :eq:`rf-split-precond` removes those. Not derived here:
:math:`\lambda_{\min}(\matr{C})`, the composition with the ramp in closed form, and the composition with the split.

**Proof:** ``tests/theory/test_refiner.py::test_block_precond`` (the first moment's split into
:math:`\matr{D}_j\vec{g}_{0j}` and the offset, symbolic; :math:`(1 + \rho)/(1 - \rho)` after diagonal scaling; the
similarity, two blocks of 2, symbolic; the congruence to :math:`\operatorname{diag}(\matr{I}, \matr{I} -
\matr{K}^T\matr{K})` and the determinant identity, :math:`\matr{K}` 2 × 2 symbolic; the block Gershgorin bound on an
exact rational example of three blocks).

**When the solve has converged.** The solve minimises :math:`\chi^2(\vec{Y}) = (\matr{G}\vec{Y} -
\vec{T})^T\matr{W}(\matr{G}\vec{Y} - \vec{T})` with symmetric positive definite weights :math:`\matr{W}`, by conjugate
gradients on :math:`\matr{A}\vec{Y} = \matr{G}^T\matr{W}\vec{T}`, :math:`\matr{A} = \matr{G}^T\matr{W}\matr{G}` (the
operator of :eq:`rf-cg`, not :eq:`rf-linear`'s left inverse), with a symmetric positive definite preconditioner
:math:`\matr{M}`. Let :math:`\vec{Y}^*` be the solution it reaches from its start (:eq:`rf-null-bias`), :math:`\vec{e}
= \vec{Y} - \vec{Y}^*`, and at step :math:`k` the residual :math:`\vec{r}_k = \matr{G}^T\matr{W}(\vec{T} -
\matr{G}\vec{Y}_k) = -\matr{A}\vec{e}_k`, :math:`\vec{z}_k = \matr{M}\vec{r}_k`, the direction :math:`\vec{p}_k` and the
step :math:`\alpha_k = \vec{r}_k^T\vec{z}_k / \vec{p}_k^T\matr{A}\vec{p}_k`. Then

.. math::
    :label: rf-stop

    \chi^2(\vec{Y}) - \chi^2(\vec{Y}^*) = \|\vec{e}\|_{\matr{A}}^2; \qquad
    |\vec{c}^T\vec{e}| \le \|\vec{e}\|_{\matr{A}}\,(\vec{w}^T\matr{A}\vec{w})^{1/2}
    \le \frac{\|\vec{e}\|_{\matr{A}}}{\sqrt{\lambda_W}}\,\operatorname{sd}(\vec{c}^T\hat{\vec{Y}})
    \quad (\vec{c} = \matr{A}\vec{w});

    \|\vec{e}_k\|_{\matr{A}}^2 - \|\vec{e}_{k+1}\|_{\matr{A}}^2 = \alpha_k\,\vec{r}_k^T\vec{z}_k; \qquad
    \ell\,\|\vec{e}_k\|_{\matr{A}}^2 \le \vec{r}_k^T\vec{z}_k \le L\,\|\vec{e}_k\|_{\matr{A}}^2,

with :math:`\lambda_W` the smallest eigenvalue of :math:`\matr{W}^{1/2}\matr{\Sigma}\matr{W}^{1/2}` (:math:`\matr{\Sigma}`
the statistics' noise covariance; :math:`\lambda_W = 1` when :math:`\matr{W} = \matr{\Sigma}^{-1}`) and :math:`\ell`,
:math:`L` the smallest nonzero and the largest eigenvalue of :math:`\matr{M}\matr{A}`. The first holds because the
normal equations cancel the cross term. The second is Cauchy-Schwarz in :math:`\matr{A}`'s inner product. The third
uses the least-squares estimate :math:`\vec{c}^T\hat{\vec{Y}} = \vec{w}^T\matr{G}^T\matr{W}\vec{T}`, whose variance is
:math:`\vec{y}^T\matr{\Sigma}\vec{y} \ge \lambda_W\vec{y}^T\matr{W}^{-1}\vec{y} = \lambda_W\vec{w}^T\matr{A}\vec{w}`
with :math:`\vec{y} = \matr{W}\matr{G}\vec{w}`. The fourth: :math:`\vec{e}_{k+1} = \vec{e}_k + \alpha_k\vec{p}_k`,
with :math:`\vec{p}_k^T\vec{r}_k = \vec{z}_k^T\vec{r}_k` (as :math:`\vec{p}_k = \vec{z}_k + \beta_k\vec{p}_{k-1}` and
:math:`\vec{p}_{k-1}^T\vec{r}_k = 0`). The last: :math:`\vec{r}^T\matr{M}\vec{r} = \vec{u}^T\matr{S}\matr{M}\matr{S}
\vec{u}` with :math:`\matr{S} = \matr{A}^{1/2}` and :math:`\vec{u} = \matr{S}\vec{e}` in its range, where
:math:`\matr{S}\matr{M}\matr{S}` has the eigenvalues of :math:`\matr{M}\matr{A}`.

So the measure of convergence is :math:`\|\vec{e}\|_{\matr{A}}`: the excess of :math:`\chi^2` over its minimum, in
units of the noise. A solve with :math:`\|\vec{e}\|_{\matr{A}} \le \varepsilon` has every combination the data
determine (every :math:`\vec{c}` in the row space) within :math:`\varepsilon` of its sd under the weights, and within
:math:`\varepsilon/\sqrt{\lambda_G}` of its true sd (:eq:`rf-stop-col`, which also shows when that second form is
empty). That is the stopping rule. Stopping there is not :eq:`rf-cost`'s filter beyond :math:`\varepsilon`
:math:`\operatorname{sd}_W`. In true sds the margin is :math:`\varepsilon/\sqrt{\lambda_G}`, which can be large for the
combinations that separate populations in merged blocks (:eq:`rf-stop-col`). There stopping does act as a filter. The
sandwich gives each reported number's true sd, and with it the margin :math:`\varepsilon\operatorname{sd}_W/\operatorname{sd}`;
it does not measure the stopping error itself. Combinations outside the row space are not determined. A preconditioned solver still moves them, obliquely in its
own metric, so their values depend on the solver and its start (:eq:`rf-null-bias`). The
residual's norm relative to its start, :math:`|\vec{r}_k|/|\vec{r}_0|`, is no such measure. It mixes unknowns of
different units, and by the last relation (with :math:`\matr{M} = \matr{I}`) it can differ from
:math:`\|\vec{e}_k\|_{\matr{A}}/\|\vec{e}_0\|_{\matr{A}}` by up to :math:`\kappa(\matr{A})^{1/2}` either way. That
factor is unbounded where :math:`\matr{A}` has a tail of small eigenvalues (a merged domain beyond its resolution,
:eq:`rf-resolution`; the weak combinations, :eq:`rf-amplify`).

How far the solve must go: a start whose error is distributed like :math:`s` times the noise (:math:`\vec{e}_0` of
covariance :math:`s^2\matr{A}^+` when :math:`\matr{W} = \matr{\Sigma}^{-1}`) has :math:`\operatorname{E}
\|\vec{e}_0\|_{\matr{A}}^2 = s^2\operatorname{rank}\matr{A}`. So the solve must reduce :math:`\|\vec{e}\|_{\matr{A}}`
by :math:`\tau = \varepsilon/(s\sqrt{\operatorname{rank}\matr{A}})`. That needs :math:`\matr{W} =
\matr{\Sigma}^{-1}`; under the per-box weights in use (:eq:`rf-box-bias`) the noise's covariance is the sandwich, and
the example below only shows the scale. For example :math:`s = 100` (a start 0.05° off
against a noise of 5 × 10\ :sup:`-4` °), rank :math:`10^5` and :math:`\varepsilon = 0.1` give :math:`\tau = 3.2 \times
10^{-6}`. :eq:`rf-cg` reaches that in 17 iterations at :math:`\kappa = 5.9`, 212 at :math:`10^3` and 668 at
:math:`10^4`.

During the solve, the fourth relation gives the error's fall per iteration from conjugate gradients' own numbers.
Summed over the next :math:`d` iterations it is a lower bound on :math:`\|\vec{e}_k\|_{\matr{A}}^2`. The last relation
gives an upper bound, :math:`\vec{r}_k^T\vec{z}_k/\ell`, once :math:`\ell` is known. The Ritz values from the same
coefficients approach from above the least eigenvalue that the start excites, which may exceed :math:`\ell`. So
they give an upper bound only once the smallest has converged, and only if the start excites it. That they
approach from above is the standard Lanczos interlacing, not proved here. Not derived here:
how far these relations hold for the iterates computed in floating point, with an operator rounded differently at
each application. The weights and :math:`\matr{\Sigma}` are below (:eq:`rf-box-cov`, :eq:`rf-gls-bias`).

**Proof:** ``tests/theory/test_refiner.py::test_stop`` (the excess of :math:`\chi^2` and the variance of
:math:`\vec{c}^T\hat{\vec{Y}}` as polynomial identities given the normal equations, any rank; Cauchy-Schwarz by
Lagrange's identity; :math:`\matr{\Sigma} - \lambda\matr{W}^{-1}` congruent to :math:`\matr{W}^{1/2}\matr{\Sigma}
\matr{W}^{1/2} - \lambda\matr{I}`; one step's fall, symbolic, and its sum over a whole run equal to
:math:`\|\vec{e}_0\|_{\matr{A}}^2`, in exact rationals on a rank-deficient system; the quadratic form of the last
relation; :math:`\operatorname{tr}(\matr{A}\matr{A}^+) = \operatorname{rank}\matr{A}`, exact; the numbers).

**The tail of the spectrum.** :eq:`rf-cg` bounds the iterations by the smallest eigenvalue. Where the spectrum runs
on towards zero (a merged domain beyond its resolution, :eq:`rf-resolution`; the weak combinations,
:eq:`rf-amplify`), what matters is how much of the start's error lies there. Write :math:`\matr{S} =
\matr{A}^{1/2}`, :math:`\matr{B} = \matr{S}\matr{M}\matr{S}` with eigenpairs :math:`(\beta_i, \vec{v}_i)`, :math:`L`
its largest eigenvalue, and :math:`\omega_i = (\vec{v}_i^T\matr{S}\vec{e}_0)^2`, the start's share of the excess
:math:`\chi^2` along :math:`\vec{v}_i` (:math:`\sum_i\omega_i = \|\vec{e}_0\|_{\matr{A}}^2`). Preconditioned conjugate
gradients make :math:`\|\vec{e}_k\|_{\matr{A}}` the least :math:`\|p(\matr{M}\matr{A})\vec{e}_0\|_{\matr{A}}` over
polynomials of degree :math:`k` with :math:`p(0) = 1`, in exact arithmetic (the standard optimality, which :eq:`rf-cg`
also uses; not proved here). Then, for every :math:`\beta^* \in (0, L)`,

.. math::
    :label: rf-cg-tail

    \|p(\matr{M}\matr{A})\vec{e}_0\|_{\matr{A}}^2 = \sum_i p(\beta_i)^2\,\omega_i, \qquad
    \|\vec{e}_k\|_{\matr{A}}^2 \le \sum_{\beta_i < \beta^*}\omega_i
    + 4\left(\frac{\sqrt{\kappa^*} - 1}{\sqrt{\kappa^*} + 1}\right)^{2k}\sum_{\beta_i \ge \beta^*}\omega_i,
    \qquad \kappa^* = \frac{L}{\beta^*}.

The first holds because :math:`\matr{S}\,p(\matr{M}\matr{A}) = p(\matr{B})\,\matr{S}`. For the second, take
:eq:`rf-cg`'s Chebyshev polynomial shifted onto :math:`[\beta^*, L]`. Below :math:`\beta^*` its argument lies between
1 and its value at 0, where :math:`T_k` is positive and increasing (:math:`T_k(\cosh t) = \cosh kt` for every
:math:`k`, by the recurrences of both sides), so
:math:`0 < p \le 1` there. On :math:`[\beta^*, L]`, :math:`|p| \le 2((\sqrt{\kappa^*} - 1)/(\sqrt{\kappa^*} + 1))^k`
as in :eq:`rf-cg`. So the eigenvalues below :math:`\beta^*` cost at most their share of the start's excess
:math:`\chi^2`, however small they are.

**Proof:** ``tests/theory/test_refiner.py::test_cg_tail`` (:math:`\matr{S}(\matr{M}\matr{S}^2)^j =
(\matr{S}\matr{M}\matr{S})^j\matr{S}` for :math:`j \le 3` and the quadratic form for a polynomial of degree 3,
2 × 2 symbolic; :math:`T_k(\cosh t) = \cosh kt` for :math:`k \le 6`; the shifted polynomial's argument on
:math:`[0, \beta^*]`).

To reach :eq:`rf-stop`'s :math:`\|\vec{e}_k\|_{\matr{A}} \le \varepsilon`,
choose :math:`\beta^*` with :math:`\sum_{\beta_i < \beta^*}\omega_i \le \varepsilon^2/2`. Then

.. math::
    :label: rf-cg-tail-k

    k \ge \frac{\sqrt{\kappa^*}}{2}\,\ln\frac{2\sqrt{2}\,\|\vec{e}_0\|_{\matr{A}}}{\varepsilon}

iterations suffice. The count is set by the start's error across the spectrum, not by the smallest eigenvalue. Two
starts differ here. A start distributed like the noise (:eq:`rf-stop`) puts :math:`\operatorname{E}\omega_i = s^2` on
every direction of the row space, so every eigenvalue counts and :math:`\kappa^*` is the full condition number. A
start whose error is white in the unknowns, of variance :math:`\sigma_0^2` (an indexer's error independent from voxel
to voxel), puts :math:`\operatorname{E}\omega_i = \sigma_0^2\,\vec{v}_i^T\matr{A}\vec{v}_i`, which is
:math:`\sigma_0^2\beta_i/m` when :math:`\matr{M} = m\matr{I}`. Then the small eigenvalues carry little of it, and
:math:`\beta^*` falls only as far as their summed weight requires. Under the ramp or split preconditioner (:eq:`rf-cost`,
:eq:`rf-split-precond`), :math:`\vec{v}_i^T\matr{A}\vec{v}_i` need not follow :math:`\beta_i`; that case is not
derived. Not derived here: :math:`\omega` for the bed's
operator and start, and the floating-point iteration, which delays conjugate gradients beyond this exact-arithmetic
bound.

**Proof:** ``tests/theory/test_refiner.py::test_cg_tail`` (the iteration count from :math:`\ln((\sqrt{\kappa} + 1)/(\sqrt{\kappa} - 1)) \ge 2/\sqrt{\kappa}`;
the white start's weight, :math:`\operatorname{E}(\vec{v}^T\matr{S}\vec{e})^2 = \sigma_0^2\vec{v}^T\matr{A}\vec{v}`).

**Computed products.** Every product is computed with some error: in float32, a sum of :math:`n` terms is off by up
to :math:`\gamma_n = nu/(1 - nu)` of the sum of their magnitudes. That is :math:`u = 2^{-24}` in float32, with matrix
products at full float32 precision as :func:`anri.utils.setup` sets, :math:`2^{-11}` at TF32, and :math:`2^{-53}` in
float64, which the refiner uses (:eq:`rf-round`). On a GPU the order of the sum,
and so the error, can change from call to call. Let a solver keep :math:`\vec{Y}_k = \vec{Y}_0 + \sum_{j<k}\alpha_j
\vec{p}_j` and :math:`\vec{r}_k = \vec{r}_0 - \sum_{j<k}\alpha_j\vec{q}_j`, with computed :math:`\vec{r}_0 = \vec{b} -
\matr{A}\vec{Y}_0 + \vec{f}_0` and :math:`\vec{q}_j = \matr{A}\vec{p}_j + \vec{f}_j`. Whatever the errors
:math:`\vec{f}`,

.. math::
    :label: rf-cg-gap

    \vec{b} - \matr{A}\vec{Y}_k = \vec{r}_k + \vec{g}_k, \quad \vec{g}_k = \sum_{j<k}\alpha_j\vec{f}_j - \vec{f}_0,
    \qquad
    \|\vec{e}_k\|_{\matr{A}} \le \|\vec{r}_k\|_{\matr{A}^+} + \|\vec{g}_k\|_{\matr{A}^+},

with :math:`\|\vec{v}\|_{\matr{A}^+} = (\vec{v}^T\matr{A}^+\vec{v})^{1/2}` on the range of :math:`\matr{A}`. The
error stops falling once the logged residual is below the gap. The gap is the products' errors weighted by
:math:`\matr{A}^+`, so it is largest along the same tail as :eq:`rf-cg-tail`: an error white in the residual's space
weights each eigenvalue :math:`\lambda` of :math:`\matr{A}` by :math:`1/\lambda`, the opposite of a white
start. Its floor is set by the operator's rounding
and its tail together, not by either alone. The gap holds the products' errors only. The rounding of the updates of
:math:`\vec{Y}` and :math:`\vec{r}` themselves adds a term of order :math:`u\,|\alpha_j|\,(|\vec{p}_j| +
|\matr{A}\vec{p}_j|)` per step, not bounded here.

**Proof:** ``tests/theory/test_refiner.py::test_cg_gap`` (the gap as a polynomial identity over three steps,
symbolic; the triangle inequality in the :math:`\matr{A}`-norm from Cauchy-Schwarz, as ``test_stop``; the float32
sum's bound, :math:`|\text{fl}(\sum x) - \sum x| \le \gamma_n\sum|x|`, by induction over the additions).

Iterative refinement removes the accumulation. Compute the true
residual to an error :math:`\bar{\vec{f}}` once per outer step, solve :math:`\matr{A}\vec{d} = \vec{r}` to a relative
:math:`\eta` in the :math:`\matr{A}`-norm in any precision, and step :math:`\vec{Y} + \hat{\vec{d}}`:

.. math::
    :label: rf-refine

    \vec{e}_{t+1} = (\hat{\vec{d}} - \vec{d}) + \matr{A}^+\bar{\vec{f}}, \qquad
    \|\vec{e}_{t+1}\|_{\matr{A}} \le \eta\,\|\vec{e}_t\|_{\matr{A}} + (1 + \eta)\,\|\bar{\vec{f}}\|_{\matr{A}^+}.

The first holds in the :math:`\matr{A}`-norm. With :math:`\matr{A}` singular, the vector identity leaves out the
error's part outside the range, which the norm does not see. So each outer step contracts the error by :math:`\eta`
down to the floor of one accurate residual, not the sum of
every product's error. The inner solve needs only :math:`\eta < 1`, so its own floor need only lie below
:math:`\eta` of the current error. Not derived here: the size of :math:`\|\vec{f}\|_{\matr{A}^+}` for the bed's
products. It needs their rounding and the tail's weights, and is measured by the dot test and repeated products
against a higher precision.

**Proof:** ``tests/theory/test_refiner.py::test_cg_gap`` (the error's identity after one outer step, symbolic, given
:math:`\vec{d} = \matr{A}^+(\vec{r}_{\text{true}} + \bar{\vec{f}})`; the bound by the triangle inequality, as
above).

**The statistics' covariance.** A soft box's statistic is a fixed linear combination of recorded cells,
:math:`T_k[f] = \sum_p F_{(k,f),p}\, r_p` with :math:`F_{(k,f),p} = u_p\,\phi_{k,p}\,f_k(\hat{\vec{g}}_p)` and
:math:`u_p = M_{\text{ref}}/(M_j L_p P_p)`, so

.. math::
    :label: rf-box-cov

    \matr{\Sigma} = \matr{F}\matr{C}\matr{F}^T, \qquad
    C_{pq} = \operatorname{Cov}(r_p, r_q),

with :math:`C_{pp}` from :eq:`rec-expected`, :math:`C_{pq}` from :eq:`rec-cov-pair`, :math:`C_{pq} = 0` between frames, between dty rows, and between cells of one frame more than :math:`2(m - 1)`
pixels apart. :math:`\matr{\Sigma}` is dense within a (row, block) of :eq:`rf-blocks`. Two blocks are coupled where
their truncated windows (:eq:`rf-truncate`) reach the same cells. Components are joined when their spots are within
:math:`(R + 1)W`, so windows of different components can overlap over up to :math:`(R - 1)W`. Each :math:`C_{pq}`
needs the cells' expected light :math:`\lambda`. It is taken from the start's populations, rendered once at pixel
level, and fixed before the fit like the windows. The weights then depend on the data only through the indexer's
populations, which were fitted to the same data, as the windows do. No bound like :eq:`rf-sandwich`'s for regions is
derived for that dependence.

**Definition:** the statistics' covariance, from :doc:`recording`; the light it is evaluated at.

**Not the full covariance as weights.** Weighting by :math:`\matr{W} = \matr{\Sigma}^{-1}` is generalised least
squares, and it breaks the window's bound. The boxes of one block share one width (:eq:`rf-blocks`). Take :math:`n`
of them at :math:`c_0 + \delta t_k` (distinct :math:`t_k`, one dimension), and let :math:`S_j = \sum_i
\partial_c^j\phi(x_i - c)|_{c_0}`, :math:`\phi(x) = e^{-x^2/2W^2}`. Then :math:`T_k = \sum_j (\delta t_k)^j S_j/j!`,
since :math:`\phi` is entire. With :math:`\matr{D}_\delta` the Vandermonde matrix :math:`(\delta t_k)^j/j!`
(:math:`j < n`), :math:`\matr{D}_\delta^{-1}\vec{T} \to (S_0, \dots, S_{n-1})` as :math:`\delta \to 0`. Generalised
least squares is unchanged by any invertible map :math:`\matr{B}` of the data (:math:`\matr{G} \to \matr{B}\matr{G}`,
:math:`\matr{\Sigma} \to \matr{B}\matr{\Sigma}\matr{B}^T`): the estimate, its covariance and its bias are the same.
So :math:`n` close boxes are the statistics :math:`S_0 \dots S_{n-1}` (checked for :math:`n = 3`; for any
:math:`n` by Taylor's theorem, :math:`\matr{D}_\delta` being invertible for distinct :math:`t_k`), which measure the light's moments up to order
:math:`n - 1` at counting precision. The first-moment model (:eq:`rf-window`) leaves the second of these, the
spread, in its remainder. For one population of :math:`V` photons, Gaussian with spread :math:`s`, centred on the
boxes (:math:`c_0` at its mean, Poisson, no cut), generalised least squares on :math:`(S_0, S_1, S_2)` with unknowns
:math:`V` and the mean gives the count a bias, in units of its sd,

.. math::
    :label: rf-gls-bias

    \frac{b_V}{\operatorname{sd}_V} = -\sqrt{\frac{V}{6}} - \frac{5\sqrt{6}}{12}\sqrt{V}\,\frac{s^2}{W^2} + O(s^4),
    \qquad \text{against} \qquad
    \frac{R_0}{\operatorname{sd}(T_0)} = -\frac{\sqrt{V}}{2}\frac{s^2}{W^2} + \frac{\sqrt{V}}{8}\frac{s^4}{W^4} + O(s^6)

for one box's count, the quantity :eq:`rf-window-width` holds below the noise. The first does not vanish as
:math:`s \to 0`: 58 sd at :math:`V = 2 \times 10^4`, whatever the width. A model with second moments moves the same
failure to the next order, since more boxes resolve higher moments.

**Proof:** ``tests/theory/test_refiner.py::test_box_weights`` (invariance under :math:`\matr{B}`, symbolic; the
Vandermonde limit to :math:`(S_0, S_1, S_2)` as a series in :math:`\delta`; the Gaussian integrals in closed form,
the bias with both unknowns and both series; the number).

So the weights are per box: each box's own features, :math:`\matr{W} = \operatorname{diag}_k(\matr{\Sigma}_{kk}^{-1})`. Then, for every :math:`\vec{c} =
\matr{A}\vec{w}` (as :eq:`rf-stop`), the remainder :math:`\vec{R}` biases the estimate by

.. math::
    :label: rf-box-bias

    |\vec{c}^T\vec{b}| = |\vec{w}^T\matr{G}^T\matr{W}\vec{R}|
    \le (\vec{w}^T\matr{A}\vec{w})^{1/2}\Big(\sum_k \vec{R}_k^T\matr{\Sigma}_{kk}^{-1}\vec{R}_k\Big)^{1/2},

each box's remainder measured against its own noise.

**Proof:** ``tests/theory/test_refiner.py::test_box_weights`` (the bias as :math:`\vec{w}^T\matr{G}^T\matr{W}
\vec{R}`, symbolic), ``tests/theory/test_refiner.py::test_stop`` (Cauchy-Schwarz by Lagrange's identity).

**Many boxes.** The bound is a root sum of squares over the boxes, and it is reached. Take one unknown informed by
:math:`n` boxes, with whitened sensitivities :math:`g_k` and remainders :math:`\rho_k` in units of each box's sd. Then

.. math::
    :label: rf-box-bias-n

    \frac{b}{\operatorname{sd}} = \frac{\sum_k g_k\rho_k}{\big(\sum_k g_k^2\big)^{1/2}} \le \Big(\sum_k\rho_k^2\Big)^{1/2},
    \qquad = \sqrt{n}\,\rho\ \text{ for } g_k = g,\ \rho_k = \rho; \qquad
    W \ge a\Big(\frac{C\sqrt{N}\sqrt{n_{\text{eff}}}}{2\varepsilon}\Big)^{1/2}
    \ \Rightarrow\ \frac{b}{\operatorname{sd}} \le \varepsilon .

A remainder of one sign in every box adds coherently. The counts' and the central second moment's
(:eq:`rf-features-remainder`) have one sign in a population's own boxes. So :eq:`rf-window-width`, which holds each box
to :math:`\rho = 1`, allows :math:`\sqrt{n}` sds on an unknown that :math:`n` of its boxes inform equally, as
:eq:`rf-bias-neff` found for the cut. Holding the bias to :math:`\varepsilon` sds needs each box at
:math:`\varepsilon/\sqrt{n_{\text{eff}}}`, which widens the windows by :math:`n_{\text{eff}}^{1/4}`. For example, 29.4
times :math:`a` instead of 7.07 at :math:`N = 10^4`, :math:`n_{\text{eff}} = 300`, :math:`\varepsilon = 1`, :math:`C = 1`.
That counts the counts' remainder alone. With all of a box's features weighted, a population's own box costs more
(:eq:`rf-features-remainder`), a further :math:`(5/3)^{1/4}` for isotropic light.
Remainders whose sign changes from box to box, like the pulls of populations on different sides of a box's centre, add
less than this; no bound below :math:`\sqrt{n}` is derived for them.

**Proof:** ``tests/theory/test_refiner.py::test_box_bias_n`` (the estimate's bias over its sd for one unknown, symbolic;
Cauchy-Schwarz; equality for equal boxes; the width solved from :math:`\tfrac{1}{2}C\sqrt{N}a^2/W^2 =
\varepsilon/\sqrt{n}`; the numbers).

**The weights against the true noise.** For :math:`\vec{c} = \matr{A}\vec{w}` the estimate's variance under the weights
is :math:`\operatorname{sd}_W^2 = \vec{w}^T\matr{A}\vec{w}`, and under the full :math:`\matr{\Sigma}` it is the sandwich.
With :math:`\vec{v} = \matr{W}^{1/2}\matr{G}\vec{w}` and :math:`\matr{C}_W = \matr{W}^{1/2}\matr{\Sigma}\matr{W}^{1/2}`,

.. math::
    :label: rf-stop-col

    \operatorname{sd}_W^2 = |\vec{v}|^2, \qquad \operatorname{sd}^2 = \vec{v}^T\matr{C}_W\vec{v}, \qquad
    \lambda_G\,\operatorname{sd}_W^2 \le \operatorname{sd}^2 \le \Lambda_G\,\operatorname{sd}_W^2,

with :math:`\lambda_G`, :math:`\Lambda_G` the extreme Rayleigh quotients of :math:`\matr{C}_W` on the column space of
:math:`\matr{W}^{1/2}\matr{G}`. Only that subspace matters, so :eq:`rf-stop`'s :math:`\lambda_W` can be replaced by
:math:`\lambda_G \ge \lambda_W`. Two boxes with correlation :math:`\rho` show both ways it can go. If they inform one
unknown with sensitivities of one sign, :math:`\lambda_G \ge 1`: treating them as independent overcounts their
information, and the error bar errs small, the safe side for :eq:`rf-stop`. If they inform two unknowns,
:math:`\lambda_G = 1 - \rho`, which goes to zero as the boxes coincide. In a merged block every population's box
weights the same light, so the combinations that separate populations have :math:`\lambda_G` near zero. There,
:eq:`rf-stop`'s :math:`\varepsilon/\sqrt{\lambda_G}` guarantee is empty. So :eq:`rf-stop` guarantees each combination
to :math:`\varepsilon\operatorname{sd}_W`. Each reported number's true sd comes from the sandwich, estimated by
:eq:`rf-probe`, and is reported beside it. No a priori bound on :math:`\lambda_G` is derived.

**Proof:** ``tests/theory/test_refiner.py::test_box_bias_n`` (both variances as quadratic forms in :math:`\vec{v}`,
symbolic; the two-box cases, symbolic in :math:`\rho` and the sensitivities).

**The weights in use: the cells' variances.** Each box's :math:`\matr{\Sigma}_{kk}` is computed with :math:`\matr{C}`
replaced by its diagonal, :math:`\sum_p F_{(k,f),p}F_{(k,g),p}\operatorname{Var}(r_p)`: one pass over the cells, where
the cells' covariances (:eq:`rec-cov-pair`) need a pass over every pair in each cell's stencil. Weights fixed
independently of the data would keep the noise from biasing the estimate (:eq:`rf-linear`). These depend on the data
through the indexer (:eq:`rf-box-cov`). Either way the weights set how the model's remainder biases the estimate
(:eq:`rf-gls-bias`). They also cost efficiency and their fit to the noise, which :eq:`rf-stop-col`'s :math:`\lambda_G`
measures against the modelled :math:`\matr{\Sigma}`. The covariances left out are non-negative
(:eq:`rf-harris`), so :math:`\matr{\Sigma}_{kk}` errs small for the counts. :math:`\matr{\Sigma}_{kk}` is factorised in
float64 and applied as :math:`\matr{A}_k = \matr{\Sigma}_{kk}^{-1/2}` to the statistics and the model, in the
code's basis (:math:`T_0`, :math:`\vec{T}_1`, :math:`T_2`). A combination with no variance in the start's light gets weight zero and is counted: an
eigenvalue below :math:`10^{-12}` of the box's largest, after each feature is scaled by its own sd
(:eq:`rf-features`).

**Definition:** the weights in use; their omission of the cells' covariances, and the light they are evaluated at
(:eq:`rf-box-cov`).

**A box's features.** For :math:`\vec{g} = \vec{c} + \vec{x}` the windows' third feature splits as :math:`(|\vec{g}|^2 -
|\vec{c}|^2)/|\vec{c}|^2 = 2\hat{\vec{c}}\cdot\vec{x}/|\vec{c}| + |\vec{x}|^2/|\vec{c}|^2`. So the basis :math:`f \in
\{1,\ \vec{x}/|\vec{c}|,\ |\vec{x}|^2/|\vec{c}|^2\}` (:math:`T_0`, :math:`\vec{T}_1`, :math:`Q`) spans the same
statistics; it is the one in which a box's information is read. Its model is
exact in the moments, like the others: :math:`\int|\vec{g} - \vec{c}|^2\,d\mu = \vec{g}_0^T\matr{Y}^C\vec{g}_0 -
2\vec{c}^T\matr{Y}^{(1)}\vec{g}_0 + |\vec{c}|^2V`. :math:`Q` holds everything :math:`T_2` adds to :math:`\vec{T}_1`,
so it carries the metric. For light :math:`\mathcal{N}(\vec{m}, \matr{S})` of :math:`V` photons (Poisson, the window
flat over the light), the features' covariance is :math:`V\operatorname{E}[\vec{f}\vec{f}^T]`, from the Gaussian moments
:math:`\operatorname{E}|\vec{x}|^2 = |\vec{m}|^2 + \operatorname{tr}\matr{S}`, :math:`\operatorname{E}[\vec{x}|\vec{x}|^2]
= \vec{m}(|\vec{m}|^2 + \operatorname{tr}\matr{S}) + 2\matr{S}\vec{m}` and :math:`\operatorname{E}|\vec{x}|^4 =
(|\vec{m}|^2 + \operatorname{tr}\matr{S})^2 + 2\operatorname{tr}\matr{S}^2 + 4\vec{m}^T\matr{S}\vec{m}`. For isotropic
light, :math:`\matr{S} = a^2\matr{I}`, at :math:`|\vec{m}| = d`, :math:`r = d/a`, :math:`\tau = a/|\vec{c}|`:

.. math::
    :label: rf-features

    \kappa_J\big(T_0, \vec{T}_1, T_2\big) = \tfrac{8}{3}\tau^{-2} + O(1)\ (r = 0),\ \approx 103\,\tau^{-2}\ (r = 5,\ \text{offset along } \hat{\vec{c}});
    \qquad \kappa_J\big(T_0, \vec{T}_1, Q\big) = 4 + \sqrt{15} = 7.87\ (r = 0),\ \approx 2.0 \times 10^3\ (r = 5),

with :math:`\kappa_J` the condition number after scaling each feature by its own sd (Jacobi), the scaling the weights
use before their eigenvalue cut. :math:`T_2` is :math:`2\hat{\vec{c}}\cdot\vec{T}_1` plus a part :math:`\tau` times
smaller, so the old basis's near-dependence grows as :math:`\tau^{-2}`: 2.7e6 at :math:`\tau = 10^{-3}`. The new
basis's does not depend on :math:`\tau`. It grows only with the light's offset, as the scaled covariance's exact
eigenstructure shows. Scaled by :math:`a`, its determinant is 6 at every :math:`r`, its largest eigenvalue grows as
:math:`r^4` and its least falls as :math:`6r^{-4}`. The near-null combination is the light's second moment about its
own mean, :math:`|\vec{x} - \vec{m}|^2/a^2 - 3`, of variance 6 at every :math:`r`. In the cell bed's merged blocks
:math:`r \lesssim L/a = 5` (:math:`L \approx 0.3°`, :math:`a \approx 0.06°`). Unscaled, with :math:`\vec{x}` in units
of :math:`|\vec{c}|`, any basis has :math:`\lambda_{\min}/\lambda_{\max} \sim \tau^4`. A cut on that ratio, such as
:math:`10^{-12}`, would zero the metric's combination for light narrower than about 0.04°. So the cut is applied after
the Jacobi scaling.

**Proof:** ``tests/theory/test_refiner.py::test_features`` (the split and the exact moment identity, symbolic; the
Gaussian moments from the moment-generating function in three dimensions, symbolic; the Jacobi-scaled covariances:
the new basis's eigenvalues at :math:`r = 0` exact, the old basis's least eigenvalue as a series in :math:`\tau` and
largest as the limit matrix's, exact; the :math:`r = 5` values from the exact characteristic polynomials; the
:math:`a`-scaled determinant, limits and near-null combination).

The weights give each combination its own noise. That is safe where each combination's remainder is small against
that noise, not just against the largest feature's. In one dimension (a Gaussian window of width :math:`W` at the box's
centre, light :math:`\mathcal{N}(m, s^2)` with :math:`m = ts`, the model of :eq:`rf-window` at the light's mean), at
leading order in :math:`s` at fixed :math:`t` (the relative error is :math:`O(s^2(1 + t^2)/W^2)`, so these hold for light well
inside the window):

.. math::
    :label: rf-features-remainder

    \frac{R}{\operatorname{sd}} = -\frac{\sqrt{V}s^2}{2W^2}\ (T_0), \qquad
    -\frac{\sqrt{V}s^2}{2W^2}\frac{5t^2 + 3}{\sqrt{t^4 + 6t^2 + 3}}\ (Q), \qquad
    -\frac{\sqrt{2}}{2}\frac{\sqrt{V}s^2}{W^2}\ \big((x - m)^2 - s^2\big).

All three are second order, the counts' order; :math:`Q`'s factor runs from :math:`\sqrt{3}` at :math:`t = 0` to 5
far off. Only the first moment about the light's own mean is first order (:eq:`rf-window-pull`). Weighting all
features at once costs more than any one does. For one population centred in its own box,
:math:`\vec{R}^T\matr{\Sigma}^{-1}\vec{R}` is 3 times the counts' alone in one dimension, and :math:`5/3` times for
isotropic light in three. So :eq:`rf-box-bias`'s bound on the bias over its sd is :math:`\sqrt{3}` or 1.29 times the counts', and
:eq:`rf-box-bias-n`'s widths need a further :math:`3^{1/4} = 1.32` or :math:`(5/3)^{1/4} = 1.14`. Several populations
in one box, and anisotropic light, are not derived. Rounding is taken path by path in the next section.

**Proof:** ``tests/theory/test_refiner.py::test_features`` (the three remainders' leading terms from closed-form
Gaussian integrals with :math:`m = ts`; the combined :math:`\vec{R}^T\matr{\Sigma}^{-1}\vec{R}` against the counts', in
one dimension and in three by separability).

**Rounding.** Everything is computed in float64 (:math:`u = 2^{-53}`). That covers the pass over the cells, the
whitening, the model and its transpose, and both the inner and outer solves of :eq:`rf-refine`. Float32 is not enough. The
per-cell :math:`|\vec{g}|^2 - |\vec{c}|^2` takes 9 roundings of size :math:`|\vec{c}|^2`:
- :math:`|\vec{g}|^2`, three squares and two additions;
- :math:`|\vec{c}|^2` formed as :math:`(\sqrt{\sum c_i^2})^2`;
- the subtraction.

In float32 that can reach :math:`9u\sqrt{V}(|\vec{c}|/a)^2/\sqrt{6} = 69` times the noise below in the example's light. A
float32 inner solve with the model in its current form has a relative error up to :math:`6\gamma_{m+8}(|\vec{c}|/a)^2/\sqrt{6}
\approx 150` at :math:`a/|\vec{c}| = 10^{-3}`, whatever :math:`V`, so :eq:`rf-refine` cannot contract.

A rounding error biases the estimate as a remainder does (:eq:`rf-box-bias`), so each box's errors are measured in
:math:`\matr{\Sigma}_{kk}`'s norm, :math:`\rho = |\matr{\Sigma}_{kk}^{-1/2}\delta\vec{T}_k|`. Take one population, Gaussian
light :math:`\mathcal{N}(\vec{m}, a^2\matr{I})` of :math:`V` photons under Poisson, the window flat over the light. Then
the per-photon combinations :math:`1`, :math:`\vec{x} - \vec{m}` and :math:`|\vec{x} - \vec{m}|^2 - 3a^2` are
uncorrelated, with noises :math:`\sqrt{V}`, :math:`\sqrt{V}a` and :math:`\sqrt{6V}a^2`, so :math:`\rho^2` is the sum
of the three parts' squares. An error of at most :math:`\delta x` in every photon's position, or errors of at most
:math:`\gamma` times the sum of the terms' magnitudes in each of a box's sums (the code's basis :math:`T_0`,
:math:`\vec{T}_1`, :math:`T_2`), give

.. math::
    :label: rf-round

    \rho_x = \sqrt{3}\,\sqrt{V}\,\frac{\delta x}{a}, \qquad
    \rho_\gamma = \gamma\sqrt{V}\,\Big[1 + \big(\sqrt{r^2 + 3} + r\big)^2 + \Big(\frac{4}{\sqrt{6}}\frac{|\vec{c}|}{a}\sqrt{r^2 + 3}\Big)^2\Big]^{1/2},

the second at leading order in :math:`a/|\vec{c}|`, the dropped terms being :math:`O(ra/|\vec{c}|)` of it. Under position
errors the first-moment part changes by :math:`\sum_p\delta\vec{x}_p` and the second-moment part by :math:`\sum_p
2(\vec{x}_p - \vec{m})\cdot\delta\vec{x}_p`, with :math:`\operatorname{E}|\vec{x} - \vec{m}| \le a\sqrt{3}`. For the sums,
the three parts are written in the features: :math:`\sum(\vec{x} - \vec{m}) = |\vec{c}|\vec{T}_1 - \vec{m}T_0` and
:math:`\sum(|\vec{x} - \vec{m}|^2 - 3a^2) = |\vec{c}|^2T_2 - 2|\vec{c}|(\vec{c} + \vec{m})\cdot\vec{T}_1 + (|\vec{m}|^2
- 3a^2)T_0`. Their magnitudes are bounded by :math:`\operatorname{E}|\vec{x}| \le a\sqrt{r^2 + 3}`.

Errors of one sign add over the boxes an estimate draws on (:eq:`rf-box-bias-n`), and a box's paths add. Rounding is
given a share :math:`\varepsilon_r` of the bias, so each box's paths must sum below
:math:`\varepsilon_r/\sqrt{n_{\text{eff}}}`: :math:`5.77 \times 10^{-3}` at :math:`\varepsilon_r = 0.1`, :math:`n_{\text{eff}} =
300`. Values below are at :math:`r = 5` for an example (:math:`V = 10^5`, :math:`a/|\vec{c}| = 10^{-3}`, :math:`n = 10^3`
cells per box) and an extreme (:math:`V = 10^8`, :math:`a/|\vec{c}| = 1.7 \times 10^{-4}`, 0.01° light, :math:`n = 10^5`),
with :math:`m = 1024` sources per block. Three requirements decide the outcome:

- **R1: the coordinates in float64.** Each cell's distortion-corrected pixel coordinates are formed in float64 from the
  stored integers and corrections. Stored in float32, a half-ulp at pixel 2000 is :math:`6 \times 10^{-5}` pixel, or
  :math:`1.7 \times 10^{-7}` Å\ :sup:`-1` in :math:`\vec{g}` at 139 mm with 75 µm pixels. That is :math:`\rho_x` of 0.19 and
  36.
- **R2: the model and its transpose in difference form.** The code holds :eq:`rf-moments`' unknowns as :math:`V`,
  :math:`\matr{D} = \matr{Y}^{(1)} - V\matr{I}` and :math:`\matr{E} = \matr{Y}^C - V\matr{I}`. Take each source with
  beam weight :math:`w`, binning turn :math:`\matr{M}` (:eq:`rf-omega-saw`), :math:`a_0 = Vw`, and window
  :math:`\phi` at :math:`\bar{\vec{g}}`. Its terms in box :math:`k` are
  :math:`|\vec{c}|\,T_1 \leftarrow \phi\,[\,a_0(\matr{M}\vec{g}_0 - \vec{c}) + w\matr{M}\matr{D}\vec{g}_0\,]` and
  :math:`|\vec{c}|^2\,T_2 \leftarrow \phi\,[\,a_0(\vec{g}_0 - \vec{c})\cdot(\vec{g}_0 + \vec{c}) + w\,\vec{g}_0^T\matr{E}\vec{g}_0\,]`,
  identities of the current model. :math:`\matr{M}\vec{g}_0 - \vec{c}` is formed as :math:`(\matr{M} -
  \matr{I})\vec{g}_0 + (\vec{g}_0 - \vec{c})`. :math:`\matr{M} - \matr{I}` comes from the turn's angle :math:`\alpha`
  about its axis :math:`\matr{K}` as :math:`\sin\alpha\,\matr{K} + 2\sin^2(\alpha/2)\matr{K}^2`. A naive
  :math:`\text{fl}(\matr{M}\vec{g}_0)` errs by about :math:`3u|\vec{c}|`, and since it changes :math:`T_1` but not
  :math:`T_2`'s :math:`|\vec{g}_0|^2`, that would cost about :math:`2 \times 10^{-4}` at the extreme. :eq:`rf-kernel`'s
  terms, at :math:`\bar{\vec{g}}`, are formed the same way: :math:`|\vec{c}|T_1` gets :math:`a_0[\tfrac{1}{2}\operatorname{tr}
  (\nabla^2\phi\matr{S}_I)(\bar{\vec{g}} - \vec{c}) + \matr{S}_I\nabla\phi]`, and :math:`|\vec{c}|^2T_2` gets
  :math:`a_0[\tfrac{1}{2}\operatorname{tr}(\nabla^2\phi\matr{S}_I)(\bar{\vec{g}} - \vec{c})\cdot(\bar{\vec{g}} + \vec{c}) +
  2\bar{\vec{g}}^T\matr{S}_I\nabla\phi + \phi\operatorname{tr}\matr{S}_I]`. The transpose is the adjoint of these
  expressions, as one function: the code's present two-step transpose cancels in the same way. The current form,
  :math:`s_1 - s_0\vec{c}` and :math:`s_2 - s_0|\vec{c}|^2`, subtracts terms totalling :math:`6V|\vec{c}|^2`. Over
  :math:`m + 8` roundings that is :math:`6\gamma_{m+8}\sqrt{V}(|\vec{c}|/a)^2/\sqrt{6}`: :math:`8.9 \times 10^{-5}` and 0.097.
  The difference form's terms total at most :math:`6V|\vec{c}|a\sqrt{r^2 + 3}`, giving :math:`4.7 \times 10^{-7}` and
  :math:`8.7 \times 10^{-5}`. That assumes :math:`\vec{g}_0` lies near the light: :math:`|\matr{M}\vec{g}_0 - \vec{c}|`,
  :math:`|\matr{M}\matr{D}\vec{g}_0|/V` and :math:`\vec{g}_0^T\matr{E}\vec{g}_0/(2V|\vec{c}|)` each at most
  :math:`a\sqrt{r^2 + 3}`. Taking :math:`\vec{g}_0` at the current means (:eq:`rf-mean-omega`) keeps it so.
- **R3: a box's cells summed pairwise beyond** :math:`10^4` **cells** (a choice that holds the extreme to a tenth of the
  budget). Sequential sums carry :math:`\gamma_n` in
  :math:`\rho_\gamma`: :math:`3.0 \times 10^{-7}` and :math:`5.6 \times 10^{-3}`, the latter using up the extreme's
  budget at :math:`n = 10^5`. At :math:`n = 10^4` it is :math:`5.6 \times 10^{-4}`. Pairwise sums carry
  :math:`\gamma_{\lceil\log_2 n\rceil}`.

Every other path is estimated, not bounded, at :math:`10^{-4}` of the budget or less in the example and a fortieth of
it at the extreme. The fortieth is the per-cell features' :math:`9u\sqrt{V}(|\vec{c}|/a)^2/\sqrt{6} = 1.4 \times
10^{-4}`; the others are smaller. The paths are each cell's :math:`\vec{g}`, the per-cell features, the metric's part,
the whitening and the residuals. Each is to be measured on the built code by emulating it against 40-digit arithmetic.
So is the transpose's rounding: it enters the normal equations as :math:`\delta\matr{G}^T` acting on the residual,
not as an error in the statistics. An error in
:math:`\matr{A}_k` itself, from its factorisation or from ``box_cov``'s rounding, changes the weights and creates no bias of its own,
since the same :math:`\matr{A}_k` whitens the data and the model. The weights still set how the remainders bias the
estimate (:eq:`rf-gls-bias`). Not derived:

- several populations per box, a window not flat over the light, and anisotropic light (the thinnest direction then
  takes :math:`a`'s place);
- cells correlated by the point spread;
- offsets other than :math:`r = 5`;
- :math:`\matr{M}`'s own departure from a rotation;
- the inputs' own accuracy, a matter of calibration.

**Proof:** ``tests/theory/test_refiner.py::test_rounding`` (the three combinations' orthogonality and noises from the
Gaussian moments; the changes under position errors; the features' rewriting, symbolic; the magnitudes; R2's two forms
of the model against :eq:`rf-moments` per source, symbolic; the numbers). **Measured:** the other paths, by emulation
of the built code (pending).

**The first moments off a box's centre.** A window of covariance :math:`\matr{\Sigma}_W` centred at :math:`\vec{c}`,
times Gaussian light of mean :math:`\vec{m}` and covariance :math:`\matr{S}`, is Gaussian light again, with its mean
pulled towards the window's centre:

.. math::
    :label: rf-window-pull

    \vec{m}_\phi - \vec{m} = -\matr{S}(\matr{S} + \matr{\Sigma}_W)^{-1}(\vec{m} - \vec{c}), \qquad
    \frac{R_c}{\operatorname{sd}} = -\sqrt{V}\,\frac{s\,(m - c)}{W^2} + O(s^3), \qquad
    \frac{b_{\hat m}}{\operatorname{sd}_{\hat m}} = -\sqrt{V}\,\frac{s\,(m - c)}{W^2} + O(s^3).

The first-moment model (:eq:`rf-window`, the prediction at the light's mean) does not have the pull. It is the second
term of :eq:`rf-window`'s remainder, the window's gradient times the light's second moment. In one dimension
(:math:`\matr{\Sigma}_W = W^2`, :math:`\matr{S} = s^2`, :math:`V` photons, Poisson, no cut), the second relation is
that remainder in the box's first moment about the light's own mean, :math:`\sum_p \phi_p(x_p - m)r_p`, over that
statistic's counting noise. The third is the bias of the mean that one box's two statistics, :math:`T_0` and
:math:`T_1`, give under the model, over its sd. The pull itself is :math:`-(m - c)s^2/(W^2 + s^2)`, exactly. All three
are first order in :math:`s/W` against the noise, where the counts' remainder is second order
(:eq:`rf-gls-bias`, :math:`-\sqrt{V}s^2/2W^2`). In a population's own box, :math:`m - c` is its prediction's error
:math:`e`, and :eq:`rf-window-width`'s least width, :math:`W^2 = (s^2 + e^2)\sqrt{V}/2`, holds the ratio to
:math:`2se/(s^2 + e^2) \le 1`. The hazard is other populations' light in shared boxes, at offsets the width rule does
not see. For the cell bed's light (:math:`s \approx 0.06°`, windows :math:`W \approx 1°`,
:math:`V = 2 \times 10^4`), a population whose light lies 0.3° from a box's centre, at the edge of a merged block, is
off by 2.5 sds in that box. In its own box, :math:`m - c` is its prediction's error: 0.42 sd at 0.05°. Holding every
population a box weights below :math:`\rho` would need :math:`W^2 \ge \sqrt{V}s|m - c|/\rho`. The pull is linear in
:math:`\matr{S}` to first order (exactly :math:`-\matr{S}(\matr{S} + \matr{\Sigma}_W)^{-1}(\vec{m} - \vec{c})`), so it is
a model term, not a remainder, wherever :math:`\matr{S}` is in the model: the instrument's
part is known (:eq:`rf-window-aniso`), the sample's spread is the second moments' (:eq:`rf-moments`).

**Proof:** ``tests/theory/test_refiner.py::test_window_pull`` (the stationary point of the two Gaussians' exponent
and the pull identity, 2 × 2 symbolic; the one-dimensional integrals in closed form, the exact pull, both series, the
second through the exact covariance of the box's estimate; the own box's ratio at the width rule's least width; the
numbers).

**The instrument's kernel in the model.** The instrument displaces each photon's recorded :math:`\vec{g}` from its
sub-volume's by :math:`\vec{u}`, independent of the sub-volume and of the other photons: the point spread (through the
detector's Jacobian, as in :eq:`rf-window-aniso`), the bandwidth and the convergence (:eq:`rf-kernel-beam`). A known
mean of :math:`\vec{u}` is part of the prediction; let :math:`\vec{u}` have mean zero and covariance
:math:`\matr{S}_I`, known per spot. The pixels' and the frames' binning are not such displacements (each is a
function of where the photon lands). For light with no spread of its own along their grids, the expansion below
needs only the recorded light's mean and covariance, and :eq:`rf-bin-cov` gives what binning does to them: its
covariance terms join :math:`\matr{S}_I` and its mean's second order joins the prediction. The beam's weight
depends on where the sub-volume diffracts, not on :math:`\vec{u}`, so a box's statistic of one population is
:math:`\int w(\vec{g})\operatorname{E}_{\vec{u}}[(\phi f)(\vec{g} + \vec{u})]\,d\nu(\vec{g})`, with :math:`\nu` the
sub-volumes' distribution. Taylor's theorem to second order in :math:`\vec{u}` gives, for :math:`h = \phi f`,

.. math::
    :label: rf-kernel

    \begin{aligned}
    \operatorname{E}_{\vec{u}}[h(\vec{x} + \vec{u})] &= h(\vec{x}) + \tfrac{1}{2}\operatorname{tr}\big(\nabla^2 h(\vec{x})\,\matr{S}_I\big) + R_u,
    \qquad |R_u| \le \tfrac{1}{6}\max\|\nabla^3 h\|\operatorname{E}|\vec{u}|^3, \\
    f = 1:&\quad \tfrac{1}{2}\operatorname{tr}(\nabla^2\phi\,\matr{S}_I), \\
    f = \vec{x} - \vec{c}:&\quad \tfrac{1}{2}\operatorname{tr}(\nabla^2\phi\,\matr{S}_I)(\vec{x} - \vec{c}) + \matr{S}_I\nabla\phi, \\
    f = |\vec{x}|^2 - |\vec{c}|^2:&\quad \tfrac{1}{2}\operatorname{tr}(\nabla^2\phi\,\matr{S}_I)(|\vec{x}|^2 - |\vec{c}|^2)
    + 2\vec{x}^T\matr{S}_I\nabla\phi + \phi\operatorname{tr}\matr{S}_I,
    \end{aligned}

with :math:`\nabla\phi = -\phi\,\matr{\Sigma}_W^{-1}(\vec{x} - \vec{c})` and :math:`\nabla^2\phi =
\phi\,(\matr{\Sigma}_W^{-1}(\vec{x} - \vec{c})(\vec{x} - \vec{c})^T\matr{\Sigma}_W^{-1} - \matr{\Sigma}_W^{-1})`. Each
term enters the model as :math:`w\,V\,\Delta_f` at the population's prediction: a known coefficient on :math:`V`, so
:math:`\matr{G}` gains no unknowns. In the first moments, :math:`\matr{S}_I\nabla\phi` is :eq:`rf-window-pull`'s
pull to first order. In the metric, :math:`\phi\operatorname{tr}\matr{S}_I` is what the point spread adds to every
photon's :math:`|\vec{g}|^2`.

**Proof:** ``tests/theory/test_refiner.py::test_kernel`` (the second-order expectation of a quadratic in
:math:`\vec{u}`, symbolic in three dimensions; the three terms from :math:`\nabla^2(\phi f)` for any :math:`\phi`,
symbolic; the gradient and Hessian of the Gaussian window). The integral form of Taylor's remainder bounds
:math:`R_u`, as in :eq:`rf-window`.

In one dimension, for a population of no spread of its own seen through a Gaussian kernel of sd :math:`s`, the model
with these terms leaves one box's estimate of the mean biased by

.. math::
    :label: rf-kernel-bias

    \frac{b_{\hat m}}{\operatorname{sd}_{\hat m}} = \sqrt{V}\,\frac{s^3 (m - c)}{W^4}\Big(\frac{3}{2} - \frac{(m - c)^2}{2W^2}\Big) + O(s^5),

against :eq:`rf-window-pull`'s :math:`-\sqrt{V}s(m - c)/W^2` without them, and its count's remainder falls from
second to fourth order in :math:`s/W`. For the cell bed's numbers above (light 0.3° off the centre) that is 0.013
sd instead of 2.5, if all of :math:`s` is the known kernel. These terms remove nothing of the sample's own spread. What remains is :eq:`rf-window`'s remainder for the sample's own extent (the indexer's error and
the spread, the second moments' part), the kernel's third moments (the sensor's depth kernel is skewed), and the
terms' variation over the light, of order :math:`\matr{S}_I/\matr{\Sigma}_W` times :eq:`rf-window`'s first-order
term.

**Proof:** ``tests/theory/test_refiner.py::test_kernel`` (in one dimension the box's estimate with the terms, in
closed form; its bias series through the exact covariance; the count's remainder series; the number).

**The beam's spreads.** A cell's :math:`\vec{g}` is reconstructed with the nominal incident wavevector
:math:`\vec{k}`: :math:`\vec{g}_{\text{rec}} = \matr{R}^T(\vec{k}_{\text{out}}|\vec{k}|/|\vec{k}_{\text{out}}| -
\vec{k})`, with :math:`\matr{R}` the sample's rotation (wedge, chi and omega) at the omega it is read at. A photon
whose incident wavevector is :math:`\vec{k}'` diffracts from :math:`\vec{G} = \matr{R}\vec{g}` where :math:`|\vec{G} +
\vec{k}'| = |\vec{k}'|`, so :math:`\vec{k}_{\text{out}} = \vec{G} + \vec{k}'` has length :math:`|\vec{k}'|`. Read at the
omega where it diffracts:

.. math::
    :label: rf-kernel-beam

    \vec{k}' = \vec{k} + \delta\vec{k},\ |\vec{k}'| = |\vec{k}|:\ \ \vec{g}_{\text{rec}} = \vec{g} + \matr{R}^T\delta\vec{k};
    \qquad \vec{k}' = (1 + \beta)\vec{k}:\ \ \vec{g}_{\text{rec}} = \frac{\vec{g}}{1 + \beta};
    \qquad \varepsilon = -\frac{\vec{G}\cdot\delta\vec{k} + \beta\,\vec{k}\cdot\vec{G}}{\vec{k}\cdot(\hat{\vec{a}}\times\vec{G})},

with :math:`\hat{\vec{a}}` the rotation axis in the lab (:math:`\hat{\vec{z}}` without wedge and chi). Both
displacements are exact. The convergence displaces :math:`\vec{g}` by the tilt itself, :math:`\matr{R}^T\delta\vec{k}`,
whatever the reflection. The bandwidth scales it, :math:`-\beta\vec{g}` to first order. The third expression is the
first-order shift :math:`\varepsilon` of the omega where the photon diffracts. With tilts :math:`\delta\vec{k} =
|\vec{k}|(a_h\hat{\vec{e}}_h + a_v\hat{\vec{e}}_v)` across the beam, of sds :math:`\sigma_h, \sigma_v`, and :math:`\beta`
of sd :math:`\sigma_\lambda`, all independent, write :math:`\varepsilon = \ell_h a_h + \ell_v a_v + \ell_\beta\beta`. Then

- :math:`\matr{S}_I` gains :math:`|\vec{k}|^2\matr{R}^T(\sigma_h^2\hat{\vec{e}}_h\hat{\vec{e}}_h^T +
  \sigma_v^2\hat{\vec{e}}_v\hat{\vec{e}}_v^T)\matr{R} + \sigma_\lambda^2\vec{g}\vec{g}^T`;
- :math:`v_I = \operatorname{Var}\varepsilon = \sigma_h^2\ell_h^2 + \sigma_v^2\ell_v^2 + \sigma_\lambda^2\ell_\beta^2`. For
  :math:`\vec{k}` along :math:`x` and no wedge or chi it is :eq:`rf-omega-kernel`'s :math:`\sigma_h^2 +
  \sigma_v^2\cot^2\eta + \sigma_\lambda^2\tan^2\theta/\sin^2\eta`;
- :math:`\vec{c}_I = \operatorname{Cov}(\vec{g}_{\text{rec}}, \varepsilon) = |\vec{k}|\matr{R}^T(\sigma_h^2\ell_h
  \hat{\vec{e}}_h + \sigma_v^2\ell_v\hat{\vec{e}}_v) - \sigma_\lambda^2\ell_\beta\,\vec{g}`, which the frames' binning
  needs (:eq:`rf-bin-cov`).

:math:`\sigma_\lambda` is relative, :math:`\Delta\lambda/\lambda`: the simulator's ``sig_wavelength`` is in ångström.

**Proof:** ``tests/theory/test_refiner.py::test_kernel_beam`` (the length of :math:`\vec{k}_{\text{out}}` from the
Ewald condition, and both displacements from it, symbolic; :math:`\varepsilon` by implicit differentiation, symbolic;
the covariances of the linear forms, symbolic; the variance on the cone at :math:`(\theta, \eta)`, symbolic).

**The binning's second moment.** A grid of step :math:`h` reads each photon at its cell's centre: omega at its frame's
centre, the detector position at its pixel's. Let :math:`y` be the photon's coordinate along the grid (omega, or a
detector axis) and :math:`u(y) = y - y_c(y)` the sawtooth of :eq:`rf-omega-saw` (:eq:`det-pixel-moments`'s
:math:`-s`). The reading is :math:`\vec{g}_{\text{rec}}(\vec{\xi}, -u)`: the reconstruction :math:`\vec{\xi}` of the
photon's true place, read :math:`u` earlier along the grid. Let :math:`\vec{n} = \partial\vec{g}_{\text{rec}}/\partial
y`, :math:`\vec{n}_2` its second derivative and :math:`\matr{A} = \partial\vec{n}/\partial\vec{\xi}`. For frames,
:math:`y` is the omega where the photon diffracts (:math:`\bar x + \varepsilon`) and the reading is a turn about the
axis: :math:`\vec{n} = -\hat{\vec{z}}\times\bar{\vec{g}}` (a later reading turns the light back),
:math:`\vec{n}_2 = -\bar{\vec{g}}_{xy}`, :math:`\matr{A}\vec{c} = -\hat{\vec{z}}\times\vec{c}`, in the sample frame. For
pixels, :math:`\vec{n}` is the detector Jacobian's column. Let :math:`(\vec{\xi}, y)` be jointly Gaussian with
:math:`\operatorname{Var}y = v`, :math:`\operatorname{Cov}(\vec{\xi}, y) = \vec{c}`, mean :math:`(\bar{\vec{\xi}}, \bar
x)` and covariance :math:`\matr{S}` of :math:`\vec{\xi}`. Taylor's theorem in :math:`(\vec{\xi} - \bar{\vec{\xi}}, u)`
to second order gives the recorded light's mean and covariance:

.. math::
    :label: rf-bin-cov

    \vec{m}_{\text{rec}} = \bar{\vec{\xi}} - \operatorname{E}[u]\,\vec{n} + \tfrac{1}{2}\operatorname{E}[u^2]\,\vec{n}_2
    - \kappa\,\matr{A}\vec{c}, \qquad
    \matr{S}_{\text{rec}} = \matr{S} + \operatorname{Var}(u)\,\vec{n}\vec{n}^T - \kappa\,(\vec{c}\,\vec{n}^T + \vec{n}\,\vec{c}^T),
    \qquad \kappa = \frac{\operatorname{Cov}(y, u)}{v}.

:math:`\operatorname{E}[u]`, :math:`\operatorname{Var}(u) = \operatorname{E}[u^2] - \operatorname{E}[u]^2` and
:math:`\operatorname{Cov}(y, u)` are :eq:`det-pixel-moments`'s series, with :math:`e_k = e^{-2\pi^2k^2v/h^2}` for
:math:`\rho_k` and the offset :math:`\bar x` from a cell's centre: :math:`\kappa = 2\sum_{k \ge 1}(-1)^{k+1}e_k\cos(2\pi
k\bar x/h)`. :eq:`rf-bin-cov`'s one-dimensional case (:math:`\vec{n} = 1`, :math:`\vec{c} = v`) is
:eq:`det-pixel-moments`' :math:`\operatorname{Var}[i]`. In more dimensions :math:`\operatorname{Cov}(\vec{\xi}, u) =
\kappa\vec{c}`, because :math:`\vec{\xi} - \vec{c}y/v` is uncorrelated with :math:`y`, hence independent of it.

The mean's first two terms are :eq:`rf-omega-saw`'s offset, and :math:`\tfrac{1}{2}\operatorname{E}[u]^2\vec{n}_2` is the
second order of its exact turn :math:`\matr{R}_z(\operatorname{E}[u])`, which the model takes. The rest,
:math:`\delta\vec{m} = \tfrac{1}{2}\operatorname{Var}(u)\,\vec{n}_2 - \kappa\matr{A}\vec{c}`, is of the covariance terms'
order and enters the model with them, as a known coefficient on :math:`V`. For frames,
:math:`2\bar{\vec{g}}\cdot\delta\vec{m} + \operatorname{tr}\Delta\matr{S} = 0` exactly: a turn keeps :math:`|\vec{g}|`,
where the covariance alone would add :math:`\operatorname{Var}(u)|\bar{\vec{g}}_{xy}|^2` to every photon's
:math:`|\vec{g}|^2`. For pixels on the Ewald sphere, :math:`\vec{n}_2` changes :math:`|\vec{g}|^2` by
:math:`-2\sin^2\theta` times the covariance's trace (2.2 % at the bed's (400), :math:`\sin\theta = 0.106`). It is left
out, as it is for the point spread in :eq:`rf-kernel`.

Where the terms hold:

- **Only the instrument's spread.** A population with no spread of its own along :math:`y` has one binning offset for
  all its sub-volumes, so the recorded light's mean and covariance are all that :eq:`rf-kernel`'s expansion needs. A
  population with its own spread along :math:`y` (a turn about the axis for frames, a spread across the detector for
  pixels) has an offset per sub-volume, which neither the mean nor :math:`\matr{S}_I` holds. Its spread adds to
  :math:`v` and :math:`\vec{c}`, with coefficients linear in the second moments once :math:`\kappa` and
  :math:`\operatorname{Var}(u)` are fixed. That part is NOT YET in the model.
- **Gaussian light.** A rest that is not Gaussian changes :math:`\operatorname{E}[u]` and :math:`\operatorname{E}[u^2]`
  term by term by at most :eq:`rf-omega-saw`'s factor :math:`\min(2, 2\pi^2k^2s_q^2/h^2)`, since
  :math:`|\operatorname{Re}(\chi_q e^{i\phi}) - \cos\phi| \le |\chi_q - 1|`. :math:`\kappa` and
  :math:`\operatorname{Cov}(\vec{\xi}, u) = \kappa\vec{c}` need the joint Gaussian and are not bounded for another rest.
- **One grid at a time.** The covariance between two grids' offsets (frames and pixels, or a pixel's two axes) is left
  out. Where one grid is wide, its offset given everything else has variance at least :math:`v_{\min}`, the light's
  own along it (the point spread, independent of omega), so the covariance is at most
  :math:`(h_1h_2/\pi)\sum_k e_k(v_{\min})/k`, with :math:`e_k(v_{\min})` the wide grid's.
- **Second order.** The remainder is third order in :math:`(u, \vec{\xi} - \bar{\vec{\xi}})`, with :math:`|u| \le h/2`.
  Terms are taken at the current mean (through :math:`\bar x`, as :eq:`rf-omega-saw`'s offset is), so the model stays
  linear.

Two limits:

- **A wide grid** (:math:`v \gtrsim h^2/4`): :math:`|\operatorname{Var}(u) - h^2/12| \le (h^2/\pi^2)\sum e_k/k^2 +
  ((h/\pi)\sum e_k/k)^2` and :math:`|\kappa| \le 2\sum e_k`, with :math:`e_k = e_1^{k^2} \le e_1^k`. The offset then
  has variance :math:`h^2/12` and is uncorrelated with the light to within those bounds (:eq:`rec-sheppard`'s average
  case, here at every position).
- **A narrow turn** (the sample's own, the case left out above): a turn :math:`\psi` diffracts at :math:`\bar x - \psi`,
  so :math:`\vec{\xi} = \bar{\vec{g}} + \varepsilon\vec{n}` and :math:`\vec{c} = v\vec{n}`. The variance along
  :math:`\vec{n}` is :math:`v + \operatorname{Var}(u) - 2\kappa v`, the variance of the frame centre it is read at:
  0 with all its light in one frame, :math:`p(1 - p)h^2 \le h^2/4` split between two with shares :math:`p, 1 - p`.

**Sizes.** For Gaussian light the central second moment :math:`\sum(|\vec{x} - \vec{m}|^2 - \operatorname{tr}\matr{S})`
of :math:`V` photons has mean 0 and variance :math:`2V\operatorname{tr}\matr{S}^2`. A covariance :math:`\Delta\matr{S}`
missing from the model shifts its mean by :math:`V\operatorname{tr}\Delta\matr{S}`, so it is off by
:math:`\sqrt{V}\operatorname{tr}\Delta\matr{S}/\sqrt{2\operatorname{tr}\matr{S}^2}` sds in that combination, which the
weights see (:eq:`rf-features`). The cell bed has a 0.7 px point spread, 75 µm pixels at 139 mm, :math:`\sigma_h =
\sigma_v = 10^{-4}` rad, :math:`\sigma_\lambda = 3 \times 10^{-5}` Å / 0.18972 Å, 0.125° frames, and a = 3.589 Å.

- **The pixels** are wide (:math:`v = 0.49h^2`, :math:`e_1 = 6.3 \times 10^{-5}`). They add :math:`h^2/12`, 17 % of
  the point spread's variance.
- **The convergence** is 0.19 px at the detector, 7 %.
- **The frames** are narrow (:math:`v/h^2 = 2 \times 10^{-3}` at :math:`\eta = 90°`).

  - Averaged over the light's place in its frame, :math:`\kappa` averages 0 and :math:`\operatorname{Var}(u)` averages
    :math:`(h^2/2\pi^2)\sum_k (1 - e_k^2)/k^2` (Parseval), a turn of :math:`1.1 \times 10^{-7}` rad². That is 0.7 % of
    one direction's point spread at (111) and 3.6 % at (400), at :math:`\eta = 90°`.
  - The average is not the typical case. Light inside one frame (:math:`\kappa \approx 1`,
    :math:`\operatorname{Var}(u) \approx v`) changes the trace along :math:`\vec{n}` by :math:`v|\vec{n}|^2 -
    2\vec{c}\cdot\vec{n}`. That is 0 for horizontal convergence at :math:`\eta = 90°`
    (:math:`\vec{c}\cdot\vec{n} = \tfrac{1}{2}\sigma_h^2|\vec{n}|^2`).
  - Light split between two frames changes it by up to :math:`h^2/4`.

The pixels and the convergence together are 24 % of the point spread's variance in both of its directions. As
:math:`2\theta \to 0`, where the convergence's plane is the detector's, that is :math:`0.19\sqrt{V}` sds per
population in the central second moment. On a flat detector the point spread's part shrinks with :math:`2\theta`
(by :math:`\cos^2 2\theta` across the ring, :math:`\cos^4 2\theta` along its radius) and the convergence's does not,
so the figure grows with :math:`2\theta`. The sample's own spread :math:`\matr{S}_s` lowers it, because
:math:`\operatorname{tr}(\matr{S}\matr{S}_s) \ge 0`. Each population's error has the sign of
:math:`\operatorname{tr}\Delta\matr{S} > 0`, so a box's populations add with one sign.

**Proof:** ``tests/theory/test_refiner.py::test_bin_cov``:

- the joint-Gaussian covariance with a sawtooth, as a double integral;
- the mean and covariance from the reading's Taylor series;
- for frames, the turn's :math:`\vec{n}`, :math:`\vec{n}_2` and :math:`\matr{A}\vec{c}`, and the kept :math:`|\vec{g}|`;
- for pixels, the sphere's curvature against the trace;
- the narrow limit, :math:`p(1 - p) \le 1/4`;
- the wide limit's bounds, term by term, and :math:`e_k = e_1^{k^2}`;
- the bound on two grids' covariance;
- Parseval, by the products' orthogonality;
- the quadratic form's mean and variance, and :math:`\operatorname{tr}(\matr{S}\matr{S}_s) \ge 0`;
- the flat detector's :math:`\cos^2 2\theta` and :math:`\cos^4 2\theta`;
- the numbers.

The one-dimensional series are :eq:`det-pixel-moments`'s proofs.

**Measured:** on the 6-ring cell bed (float64, weighted by the cells' variances), the truth's whitened residual rms
(:math:`T_0`; :math:`\vec{T}_1`; :math:`T_2`) changes as the model gains each term:

- with the point spread and a bandwidth of 3e-5 alone: 3.9; 155, 154, 231; 321;
- with the pixels' :math:`h^2/12`: 3.8; 43, 44, 67; 98;
- with the convergence too: 3.8; 13, 20, 6.6; 10;
- with the bed's bandwidth: no change.

Adding the frames' terms to that model raised the median whitened residual per box, from 15.9 to 20.5. Three
other terms were corrected next, each measured on its own: the factor divided out per cell (:eq:`rf-kernel-lp`;
15.9 to 13.4), the parallax (:eq:`rf-parallax-exact`, not yet in the code then; to 11.3) and the closed form
(:eq:`rf-kernel-exact`; to 10.5). With these three, the frames' terms lower it instead. The light's own statistics
(the truth rendered at pixel level, no cut, no noise) against the model at the truth then have a median of 0.65
sds per box (90 % below 1.47). The data against the model give 2.19, and the data against the light's expected
record (the Poisson noise) 2.04; the expected record against the light (the cut) 0.09. A few faint boxes (beam
weight :math:`3 \times 10^{-4}`) are at up to 1.3e4 sds against the data and 2.5e3 against the light: most of it
the cut.

**The kernel's terms in closed form.** :eq:`rf-kernel` expands the window to second order in :math:`\matr{S}_I`. For
the counts that leaves a relative error of :math:`O(s^4/W^4)`, but not for the second moment, whose own size is
:math:`s^2`. In one dimension, for light :math:`\mathcal{N}(c, s^2)` at a box's centre and a window of width
:math:`W`, the expansion errs in the windowed central second moment per count by :math:`+\tfrac{3}{2}s^2/W^2 +
\tfrac{3}{4}s^4/W^4 + \dots` (relative), and in the counts by :math:`-\tfrac{3}{8}s^4/W^4`. That combination has the
least noise of all (:eq:`rf-features`). So the light's Gaussian part enters in closed form instead. A Gaussian window
times Gaussian light is Gaussian. For light :math:`\mathcal{N}(\vec{m}, \matr{S})` of :math:`V` photons, with
:math:`\vec{d} = \vec{m} - \vec{c}` and :math:`\matr{K} = \matr{S}(\matr{S} + \matr{\Sigma}_W)^{-1}`:

.. math::
    :label: rf-kernel-exact

    \operatorname{E}[\phi f] = \phi_e\operatorname{E}'[f], \qquad
    \phi_e = \det(\matr{I} + \matr{S}\matr{\Sigma}_W^{-1})^{-1/2}\exp\!\big(-\tfrac{1}{2}\vec{d}^T(\matr{S} +
    \matr{\Sigma}_W)^{-1}\vec{d}\big), \qquad \vec{\mu} = \vec{m} - \matr{K}\vec{d}, \qquad
    \matr{P} = \matr{S} - \matr{K}\matr{S},

with :math:`\operatorname{E}'` over :math:`\mathcal{N}(\vec{\mu}, \matr{P})`. So the features are :math:`\phi_e`,
:math:`\phi_e(\vec{\mu} - \vec{c})` and :math:`\phi_e\big(|\vec{\mu}|^2 - |\vec{c}|^2 + \operatorname{tr}\matr{P}\big)`.
:math:`\vec{\mu}` is :eq:`rf-window-pull`'s pulled mean, and to first order in :math:`\matr{S}` the three are
:eq:`rf-kernel`'s terms. :math:`\matr{S}` is the instrument's (:math:`\matr{S}_I`, with :eq:`rf-bin-cov`'s frame terms
where they are used).

The model stays linear as before. :math:`\phi_e`, :math:`\matr{K}` and :math:`\operatorname{tr}\matr{P}` are taken at
the current mean, all of it (the moments' part, the binning, the parallax), as the window is. :math:`V`'s
coefficients are the three features with :math:`\vec{m}` that mean. The moments beyond :math:`V`'s then enter with
:math:`\phi_e` as they did with :math:`\phi`, their own pull being in the current mean's. That is the linearisation at
the current mean: its Jacobian drops the change of :math:`\phi_e`, :math:`\matr{K}` and :math:`\vec{\mu}` with the
moments (for a radial shift :math:`2\phi_e\vec{c}^T(\matr{I} - \matr{K})\vec{c}` in :math:`T_2` against
:math:`2\phi_e|\vec{c}|^2`, an :math:`O(s^2/W^2)` difference), as :eq:`rf-mean-omega`'s outer iteration does for the
window. The model's value at the current mean is exact.

The window's truncation (:eq:`rf-truncate`) is not in the closed form. It changes each feature by at most the
predicted light beyond the truncation radius times :math:`e^{-R^2/2}|f|`. The terms of :eq:`rf-kernel-lp` stay at
second order. Their expansion parameter is :math:`s|\nabla\ln\ell|`, not :math:`s/W`, and it is small (measured on the cell
bed: a median of 0.002).

**Proof:** ``tests/theory/test_refiner.py::test_kernel_exact`` (completing the square for a Gaussian window and
Gaussian light, symbolic in two dimensions, and the determinant identity; the first-order series of
:math:`\phi_e`, :math:`\vec{\mu}` and :math:`\operatorname{tr}\matr{P}`, and of the assembled features against
:eq:`rf-kernel`'s, for any Gaussian window; in one dimension the exact counts and second moment and the expansion's
errors, as series).

**The factor each cell is divided by.** :eq:`rf-statistic` divides each cell by :math:`\ell = LP` at the cell's own
:math:`\hat{\vec{g}}_p`: the read :math:`\hat{\vec{k}}_{\text{out}}` with the nominal :math:`\hat{\vec{k}}`. A photon
carries the factor of its own directions, :math:`\ell(\hat{\vec{k}}', \hat{\vec{k}}'_{\text{out}})`. The two differ by
how the instrument moved it:

- **The point spread and the pixels** move :math:`\hat{\vec{k}}_{\text{out}}` at a fixed :math:`\hat{\vec{k}}`. The
  ratio is :math:`\ell(\vec{g})/\ell(\vec{g} + \vec{u})`, with :math:`\ell` a function of :math:`\vec{g}` through
  :math:`\vec{k}_{\text{out}} = \vec{k} + \matr{R}\vec{g}` at the omega where it diffracts.
- **The bandwidth** leaves both directions as they are (:math:`\vec{g}/(1 + \beta)` read with the nominal
  :math:`\vec{k}` is the true :math:`\hat{\vec{k}}_{\text{out}}`). The division is exact.
- **The convergence** tilts :math:`\hat{\vec{k}}`. The ratio's logarithm, read over own, is to first order
  :math:`\lambda_h a_h + \lambda_v a_v`, from the exact ratio through the omega where the photon diffracts.
- **The frames** turn :math:`\vec{g}` at a fixed :math:`\vec{k}_{\text{out}}`. :math:`\ell` depends on the two
  directions alone (with the axis and the polarisation fixed in the lab), so the frames do not enter.

For the first, with :math:`h = \phi f`, :math:`\lambda(\vec{u}) = \ln\ell(\vec{g} + \vec{u}) - \ln\ell(\vec{g})`,
:math:`\vec{a} = \nabla\ln\ell` and :math:`\matr{B} = \nabla^2\ln\ell` at :math:`\vec{g}`, and :math:`\matr{S}` the
point spread's and the pixels' covariance, to second order in :math:`\vec{u}`:

.. math::
    :label: rf-kernel-lp

    \operatorname{E}_{\vec{u}}\Big[h(\vec{g} + \vec{u})\,e^{-\lambda(\vec{u})}\Big]
    = h + \tfrac{1}{2}\operatorname{tr}(\nabla^2h\,\matr{S}) - \nabla h^T\matr{S}\vec{a}
    + h\,q, \qquad q = \tfrac{1}{2}\vec{a}^T\matr{S}\vec{a} - \tfrac{1}{2}\operatorname{tr}(\matr{B}\matr{S}).

For the convergence, :math:`\matr{S}\vec{a}` is replaced by :math:`\operatorname{Cov}(\vec{u}, \lambda) =
|\vec{k}|\matr{R}^T(\sigma_h^2\lambda_h\hat{\vec{e}}_h + \sigma_v^2\lambda_v\hat{\vec{e}}_v)` and :math:`q` gains
:math:`\tfrac{1}{2}\operatorname{Var}\lambda`; :math:`\lambda`'s second derivatives are of the tilt's order squared
and left out. The first two terms are :eq:`rf-kernel`'s. To this order the rest is the light moved by
:math:`-\matr{S}\vec{a}` and scaled by :math:`1 + q`: per feature,

- :math:`T_0`: :math:`-s + \phi q`;
- :math:`\vec{T}_1`: :math:`(\vec{x} - \vec{c})(-s + \phi q) - \phi\matr{S}\vec{a}`;
- :math:`T_2`: :math:`(|\vec{x}|^2 - |\vec{c}|^2)(-s + \phi q) - 2\phi\vec{x}^T\matr{S}\vec{a}`,

with :math:`s = \nabla\phi^T\matr{S}\vec{a}`. Each is a known coefficient on :math:`V`, so :math:`\matr{G}` gains
no unknowns.

The rotation Lorentz factor is :math:`1/|\hat{\vec{a}}_\omega\cdot(\hat{\vec{k}}\times\hat{\vec{k}}_{\text{out}})|`,
:math:`1/(\sin 2\theta\,|\sin\eta|)` for a vertical axis with :math:`0 < 2\theta, \eta < \pi`. Its logarithm's
derivatives are :math:`-\cot\eta` along :math:`\eta` and :math:`-\cot 2\theta` along :math:`2\theta`, largest where
:math:`|\sin\eta|` and :math:`2\theta` are small. Light spread along the ring by the point spread and the pixels alone,
by :math:`\sigma_\eta`, has its mean moved by :math:`\sigma_\eta^2\cot\eta`, which is :math:`\sigma_\eta|\cot\eta|` of
its own sd per photon. A sample's own spread adds to the sd but not to the shift. For a sample's own spread the factor
divided out is the sub-volume's own, as :eq:`rf-weight` requires: the terms concern the instrument's displacement
only.

**Proof:** ``tests/theory/test_refiner.py::test_kernel_lp`` (the expansion with Gaussian moments, symbolic in three
dimensions; the three features' terms from :math:`\nabla(\phi f)` by differentiation, for any :math:`\phi`; the
Lorentz factor for a vertical axis and its logarithmic derivatives, symbolic; the bandwidth's exact division,
symbolic).

**One forward model.** The statistics' model and the renderer (:mod:`anri.fwd.render`) must be one model, not two
that each approximate the same physics. The renderer gives every cell :math:`p` of a peak's window, in one dty row, its
expected light :math:`\lambda_p`: the peak's amplitude (density, :math:`|F|^2`, Lorentz and polarisation, the beam's
weight folded over its omega profile and each frame's residual of it, transmission) times the cell's share of its
Gaussian (point spread, bandwidth, convergence, the population's own spread), and nothing outside the window
(:func:`anri.fwd.render.render_peaks`). A source (one population's peak in one row, :eq:`rf-blocks`) is read by a box
as :math:`T_k[f] = \sum_p u_p\,\lambda_p\,\phi_k(\vec{g}_p)f_k(\vec{g}_p)` without the cut and the noise
(:eq:`rf-statistic`): :math:`\vec{g}_p` and :math:`u_p` are the cell's reading and the factor it is divided by. So the
statistic is :math:`\int h\,dQ` with :math:`h = \phi_k f_k` and :math:`Q = \sum_p u_p\lambda_p\,\delta_{\vec{g}_p}`,
the source's light as the statistics read it. Let :math:`M`, :math:`\vec{m}` and :math:`\matr{S}` be :math:`Q`'s mass,
mean and covariance. The model replaces :math:`Q` by :math:`M\,\mathcal{N}(\vec{m}, \matr{S})` and takes each
feature in closed form (:eq:`rf-kernel-exact`). For every polynomial :math:`p` of degree at most 2, :math:`\int p\,dQ =
M\operatorname{E}_{\mathcal{N}}[p]`, since both are :math:`M(p(\vec{m}) + \tfrac{1}{2}\operatorname{tr}(\nabla^2 p\,
\matr{S}))`. So, with :math:`T_2h` the second-order Taylor polynomial of :math:`h` at :math:`\vec{m}`,
:math:`\|\vec{v}\|_W = (\vec{v}^T\matr{\Sigma}_W^{-1}\vec{v})^{1/2}` and :math:`W` the window's largest sd,

.. math::
    :label: rf-render-equiv

    \Delta_f = \int h\,dQ - M\operatorname{E}_{\mathcal{N}}[h] = \int (h - T_2h)\,d(Q - M\mathcal{N}), \qquad
    |\Delta_f| \le \frac{L_f}{6}\Big(\sum_p u_p\lambda_p\|\vec{g}_p - \vec{m}\|_W^3 + M\big((\operatorname{tr}\matr{S}_W)^2
    + 2\operatorname{tr}\matr{S}_W^2\big)^{3/4}\Big),

    L_1 = \ell_0, \qquad L_{\vec{x} - \vec{c}} = \frac{W}{|\vec{c}|}\big(e^{-1/2}\ell_0 + \ell_1\big), \qquad
    L_{|\vec{x}|^2 - |\vec{c}|^2} = \frac{2W|\vec{c}|(e^{-1/2}\ell_0 + \ell_1) + W^2(2e^{-1}\ell_0 + 2e^{-1/2}\ell_1 +
    \ell_2)}{|\vec{c}|^2},

with :math:`\matr{S}_W = \matr{\Sigma}_W^{-1}\matr{S}` and :math:`\ell_k = \max_s |d^3(s^ke^{-s^2/2})/ds^3|`:
:math:`\ell_0 = 1.3801` (at :math:`s^2 = 3 - \sqrt{6}`), :math:`\ell_1 = 3` (at 0), :math:`\ell_2 = 4.4560`. The bound is
Taylor's remainder, :math:`|h - T_2h| \le \tfrac{1}{6}L_f\|\vec{x} - \vec{m}\|_W^3`, with :math:`L_f` bounding
:math:`h`'s third derivative along any line, per unit of :math:`\|\cdot\|_W`. In the window's whitened coordinates a line
is :math:`\vec{z}_\perp + s\hat{\vec{v}}`, with :math:`b = |\vec{z}_\perp|` its distance from the box's centre. On it
:math:`\phi = e^{-b^2/2}e^{-s^2/2}` and :math:`f` is a polynomial in :math:`s` of degree :math:`k \le 2`, whose
coefficients are at most :math:`W b` and :math:`W` (:math:`\vec{x} - \vec{c}`, over :math:`|\vec{c}|`), or
:math:`2|\vec{c}|Wb + W^2b^2`, :math:`2|\vec{c}|W + 2W^2b` and :math:`W^2` (the metric's, over
:math:`|\vec{c}|^2`); :math:`b^ne^{-b^2/2}` is at most :math:`e^{-1/2}` (:math:`n = 1`) and :math:`2e^{-1}` (:math:`n = 2`).
The Gaussian's third absolute moment is at most its fourth's to the power 3/4, which is the bracket's second term.

So the model and the renderer have the same mass, mean and covariance in every source by construction, and differ in
each feature only by :math:`Q`'s departure from its moment-matched Gaussian under the window, of third order in
:math:`\|\vec{g} - \vec{m}\|_W`: the light's extent over the window's width, cubed. Everything the renderer puts into
:math:`Q` (the beam's fold and residuals, the pixels and frames, every factor and every spread, and its own
approximations, such as its window and its joint of slow, fast and omega) is then in the model too. The model computes
none of it again. :eq:`rf-kernel-beam`, :eq:`rf-bin-cov`, :eq:`rf-kernel-lp` and :eq:`rf-parallax-exact` describe what
:math:`Q`'s moments hold and give their sizes; they are not separate paths of the code. The bound is the worst case,
over the sign of every term; where :math:`Q` is symmetric about :math:`\vec{m}` the third-order term vanishes and the
difference is of fourth order. Two more terms, each bounded as before: the window's truncation (:eq:`rf-truncate`;
the model's window is not truncated, so it differs from the statistic by at most :math:`e^{-R^2/2}\sum u_p\lambda_p
|f(\vec{g}_p)|` over the cells beyond :math:`R`), and light of another block's sources (:eq:`rf-blocks`). Whether the
renderer's cells are right is the renderer's question, settled against an exact integral of its Gaussian, not here.

The model stays linear in the unknowns as before: :math:`M`, :math:`\vec{m}` and :math:`\matr{S}` are taken from the
renderer at the current state, once per outer step (:eq:`rf-mean-omega`), and :eq:`rf-kernel-exact`'s linearisation
applies to them.

**Proof:** ``tests/theory/test_refiner.py::test_render_equiv`` (a polynomial of degree 2 against a discrete measure and
against the Gaussian of the same mass, mean and covariance, symbolic; the difference's form; the three
:math:`\ell_k` from the roots of their derivatives, at 30 digits; :math:`b^ne^{-b^2/2}`'s maxima; the coefficients on a
line, symbolic; the Gaussian's fourth absolute moment, symbolic, and Lyapunov's inequality).

The cost per iteration is set by :math:`F` and the reflections per voxel. Sub-populations per bin
(:eq:`rf-bin-moments`) multiply :math:`F` by the bins each voxel lights. The iterations are set by the beam's
sampling, not by the grid's size, once preconditioned.

Soft boxes in blocks
--------------------

A soft box's coefficient for another population's light is its window at that population's spot,
:math:`\phi_k(\bar{\vec{x}}_{k'})`, with :math:`\vec{x}` a spot's angles along and across the ring and in omega
(:eq:`rf-window`, :eq:`rf-mean-omega`). It depends on both populations, so :math:`\matr{G}` is not a sum of
projections with one weight per voxel: in each row, a box couples to every population whose spot its window reaches.
Three exact steps make that cost finite.

**Truncation.** The window is cut at :math:`RW` from its centre :math:`\vec{x}_k`, in the statistic's cells and in
the model's coefficients alike. Beyond the cut, for :math:`R \ge 1`, the Gaussian and its gradient are at most

.. math::
    :label: rf-truncate

    e^{-|\vec{x} - \vec{x}_k|^2/2W^2} \le e^{-R^2/2}, \qquad
    \big|\nabla e^{-|\vec{x} - \vec{x}_k|^2/2W^2}\big| \le \frac{R}{W}\,e^{-R^2/2}
    \qquad (|\vec{x} - \vec{x}_k| \ge RW),

and the fade (:eq:`rf-fade`) only multiplies them by a factor in :math:`[0, 1]`. So the cut changes a statistic by at
most :math:`e^{-R^2/2}` times the recorded light beyond :math:`RW` (each cell's :math:`|f|/(LP)`), and the model by as
much of the predicted light there: :math:`1.5 \times 10^{-8}` of it at :math:`R = 6`. Both are computed from the data
and the predictions and go into :math:`\bar\Delta` (:eq:`rf-linear`); the gradient's bound does the same for the
mean-omega step.

**Proof:** ``tests/theory/test_refiner.py::test_window_truncate`` (the Gaussian and its gradient's length fall beyond
:math:`W`; the number at :math:`R = 6`).

**Blocks.** On one ring, join two populations when their spots predicted by the indexer are within :math:`(R + 1)W`
of each other, :math:`W` the larger of their widths (:eq:`rf-window-width`). Within each connected component
:math:`C`, every window takes the component's width :math:`W_C = \max_{k \in C} W_k`, and the joins are made again with
it until the components stop growing; widths only grow, so this ends. :math:`W_C` is at least each member's own
width, so :eq:`rf-window-width` holds in every box: a wider window costs noise, never accuracy. The extra :math:`W` in
the joins is the margin for the means' moves in :eq:`rf-mean-omega`: :eq:`rf-window-width` gives :math:`W \ge a \ge e`
wherever :math:`C\sqrt{N} \ge 2`, so a mean that moves by less than :math:`W` from the indexer's spot never comes within
:math:`RW` of another component's box; a run reports any that moves further. Then, in row :math:`b`,

.. math::
    :label: rf-blocks

    \matr{G}_{bC} = \matr{\Phi}_{bC}\,\matr{D}_{bC}, \qquad
    (\matr{\Phi}_{bC})_{kk'} = e^{-|\vec{x}_k - \bar{\vec{x}}_{k'}|^2/2W_C^2}
    \ \text{ if } |\vec{x}_k - \bar{\vec{x}}_{k'}| \le RW_C, \text{ else } 0, \qquad
    \matr{G}_{bC}^T = \matr{D}_{bC}\,\matr{\Phi}_{bC}^T,

with :math:`k` over the boxes of :math:`C` in row :math:`b`, :math:`k'` over its populations lit in that row, and
:math:`\matr{D}_{bC}` holding, per population, the beam's weight, :math:`|F_h|^2 A_{k'h}`, the fade at its spot and
the features' coefficients (:eq:`rf-window`). :math:`\matr{G}` is block-diagonal over (row, component). The box
centres stay at the indexer's spots and the sources move to the current means, so :math:`\matr{\Phi}_{bC}` is not
symmetric; its transpose costs the same.

So computed by blocks, :math:`\matr{G}` equals the full :math:`\matr{G}` with every window truncated at :math:`RW`,
exactly; the truncation itself is bounded by :eq:`rf-truncate`, not exact.

**Proof:** ``tests/theory/test_refiner.py::test_blocks`` (the window times the source's factors, for any three
populations and features; zero across components), ``tests/theory/test_refiner.py::test_blocks_exact`` (the reverse
triangle inequality, with Cauchy-Schwarz by Lagrange's identity; the margin; :math:`W \ge a` iff
:math:`C\sqrt{N} \ge 2`). The components and their widths are a **Definition**.

**Cost.** A block of :math:`m` spots holds :math:`m^2` pairs, and each of its :math:`m` boxes meets all :math:`m`, so
one application of :math:`\matr{G}` or :math:`\matr{G}^T` evaluates

.. math::
    :label: rf-block-cost

    n_{\text{pairs}} = \sum_{b, C} m_{bC}^2 = \sum_{\text{boxes}} m_{\text{box}}

kernel entries, each an exponential shared by every feature and unknown. Nothing is stored: each application
recomputes the kernel.

**Proof:** ``tests/theory/test_refiner.py::test_block_cost`` (the double count).

**Measured:** on the z45 index (2026-11-14; 611,224 populations), a box's population has on the same ray (within the
beam's FWHM) a mean of 294 populations within 1° of its orientation (median 238, 90th percentile 621, 99th 873), and
305 within 4°: the grain's chord, whatever :math:`W` in that range. With :math:`1.15 \times 10^9` box rows
(:math:`|\sin\eta| > 0.2`), that is :math:`3.5 \times 10^{11}` pairs per application, about :math:`10^{13}`
floating-point operations: minutes or less on one GPU, against the :math:`10^9` spot rows of a first-moment fit
without soft boxes.

A Taylor expansion of the kernel's cross term :math:`e^{\vec{x}_k\cdot\bar{\vec{x}}_{k'}/W^2}` about a component's
centre would replace :math:`m^2` by about :math:`2\binom{p + 3}{3}m` terms, 35 per side at order 4. At :math:`m \approx
300` that saves a few times, at the price of a truncation bound that grows where :math:`|\cot\eta|` stretches the spots
in omega. It is not used.

Several slices
--------------

Everything above treats one slice. A stack of slices has frequencies along :math:`z` too. The rays are horizontal,
so a frequency :math:`\vec{k} = \vec{k}_h + k_z\hat{\vec{z}}` is carried by :math:`\hat{\vec{\xi}} =
\hat{\vec{z}}\times\hat{\vec{k}}_h` whatever :math:`k_z`, and the weak part is still the row
:math:`\hat{\vec{\xi}}^T\hat{\matr{\beta}}` (:eq:`lim-slice`). With :math:`\hat{\vec{n}} =
\hat{\vec{k}}\times\hat{\vec{\xi}}`, the Nye tensor of a plane wave is :math:`\hat{\matr{\alpha}}\vec{m} =
i\hat{\matr{\beta}}(\vec{m}\times\vec{k})` for any :math:`\vec{m}`, and

.. math::
    :label: rf-3d

    \hat{\vec{n}}\times\vec{k} = |\vec{k}|\,\hat{\vec{\xi}}, \qquad
    \hat{\vec{\xi}}\times\vec{k} = -|\vec{k}|\,\hat{\vec{n}}, \qquad
    \hat\beta_{\xi\xi} = \frac{\hat\alpha_{\xi n}}{i|\vec{k}|}, \qquad
    \hat\beta_{\xi n} = -\frac{\hat\alpha_{\xi\xi}}{i|\vec{k}|}, \qquad
    \frac{\partial\hat{\matr{\alpha}}}{\partial\hat\beta_{\xi k}} = 0:

:eq:`lim-weak-parts` with :math:`\hat{\vec{z}}` replaced by :math:`\hat{\vec{n}}`, normal to :math:`\vec{k}`, which
leans from :math:`\hat{\vec{z}}` towards :math:`\vec{k}_h` as :math:`\vec{k}` tilts. Two weak numbers are dislocation
content with Burgers vector along the ray; the third, :math:`\beta_{\xi k}`, is the gradient along :math:`\vec{k}` of the
displacement along the ray, which no dislocation density fixes. A frequency along :math:`z` itself (:math:`\vec{k}_h =
0`) is carried by every horizontal ray, whose :math:`\vec{g}_0` span all directions: it is seen whole. So a stack adds
no weak directions beyond the slice's.

**Proof:** ``tests/theory/test_refiner.py::test_three_dimensional_weak``

The guarantee
-------------

Under (A1)-(A6). Soft boxes taken from an indexer fitted to the same data are random. Their selection changes a
statistic by at most the recorded light times the weights' change over the indexer's uncertainty (:eq:`rf-sandwich`),
measured from the data and added to the bias bound. Each population's extent :math:`a` in :eq:`rf-window-width` comes
from the indexer's error and spread, and is a statistical bound, not a hard one. Light below the cut is not recorded,
so no measurement gives that extent: it is an input of the bound, from a model. The doubled widths test it
(:eq:`rf-width-check`).

1. **Noise** biases nothing (:eq:`rf-linear`). Error bars come from blocks that are independent exactly
   (:eq:`rf-harris`), with no noise model.
2. **Spot shape** enters nowhere in :math:`\matr{G}`. It enters only through the bounded terms 3-7.
3. **The cut** biases each region's statistics by at most :math:`\kappa_c \sum_R |f_p - m|/(LP)_p`
   (:eq:`rf-cut-bound`), a number of the geometry. No estimator can do better than bound it (:eq:`rf-no-unbiased`).
4. **The group rule** biases by at most :eq:`rf-group` where every lit cell's neighbours hold enough light, and by an
   unbounded amount otherwise: the faint compact spots of :doc:`recording`.
5. **The pixels** bias a feature by at most its gradient times :eq:`rf-alias-bound`. Omega binning biases nothing in
   the strain (:eq:`rf-invariant`) and, in the rotation about the axis, at most :eq:`rf-omega-bound` under (A6).
6. **The beam's weight within a peak** biases a centred feature by at most :eq:`rf-beam-first` plus
   :eq:`rf-beam-taylor`'s remainder, growing as :math:`\kappa\,\operatorname{sd}(\tilde f)`. This is the only term in
   which a population's own omega profile matters, and it is small only where :math:`\kappa \ll 1`
   (:eq:`rf-beam-closure`). The indexer's error in each population's mean omega enters linearly, and its remainder
   with :math:`\kappa_w` (:eq:`rf-window-norms`).
7. **Overlap** costs nothing: each soft box's statistics are linear in the moments of every population they reach,
   within the remainder of :eq:`rf-window`, held below the noise by the widths (:eq:`rf-window-width`). No region has to
   be complete or merged.
8. **Unmeasured cells** (module gaps, masked pixels, the detector's and the scan's edges) bias nothing, since every
   window fades to zero before them (:eq:`rf-mask`), and no spot is dropped. Shared pixels are not corrected for
   (:eq:`rec-shared`, :eq:`rf-alias-wide`).

The refiner reports, per population, :math:`\hat{\vec{Y}}`, its block-sandwich covariance, and the bias bound
:math:`\sum_j |A_{ij}|\bar\Delta_j`, and the doubled widths' verdict with :math:`\kappa_w`. That bound is computed from
the geometry, the soft boxes and the point spread's
:math:`\chi(2\pi k)`, not from any spot shape, but it needs one solve per reported number and grows as
:math:`\sqrt{n_{\text{eff}}}` against the noise (:eq:`rf-bias-neff`). At the scale of a map it is computed for chosen
functionals only, and every voxel gets the sign-probe scale instead (:eq:`rf-probe`). Where the bound exceeds the error
bar, the estimate is limited by what the data cannot say, and the report says so.

What it costs, against :doc:`limits`:

- Information within a cell (the pixels' sub-cell information for spots narrower than about 0.3 px,
  :eq:`det-crlb`) is unused, since only a shape could use it.
- Merged populations are determined only through the tomography of their ray sums. That is the Fourier slice's limit,
  with its weak combinations (:eq:`lim-seen-weak`); the bias terms reach the map along those combinations amplified by
  up to :math:`1/\sin\theta` for the first moments and :math:`1/\sin^2\theta` for the metric's :math:`C_{\xi\xi}`
  (:eq:`rf-amplify`).

What is left out
----------------

- **The instrument's omega shift** correlated with :math:`\vec{D}` (:eq:`rf-instrument`), at second order.
- **The beam's weight within a peak, modelled.** Its first-order term is linear in :math:`\matr{Y}^{(2)}`
  (:eq:`rf-beam-first`) but is only bounded here. Deformed populations far from the axis have :math:`\kappa \gtrsim 1`
  and no moment model holds for them (:eq:`rf-beam-closure`). With soft boxes held at their noise, the limit is
  stricter: :math:`a \le W_{\text{beam}}(2/\sqrt{N})^{1/2}` (:eq:`rf-window-width`). How to refine those populations
  is not decided: populations split finer by the indexer, or the occupancy model :eq:`rf-beam-exact` itself, in which
  unmeasured cells simply drop out. An earlier version of this page had regions that follow the sinogram, bounding the
  move by the merged length and the frame's width instead of the distance from the axis; they are in the repository's
  history, not in the method.
- **Parallax at second order in** :math:`\epsilon`: :eq:`rf-parallax-exact` is exact, but its expansion is written to
  first order only.
- **Anisotropic boxes**: windows are anisotropic (:eq:`rf-window-aniso`), with the instrument's anisotropy, but the
  indexer gives only an isotropic spread per population (:doc:`populations`), so the spread's part of
  :math:`\matr{S}`, and :eq:`rf-arc-box`, use an isotropic bound until it reports an anisotropic one.
- **Absorption's variation within a spot** is bounded by :eq:`rf-weight-bound`; its exact coefficient through
  :math:`\matr{Y}^{(2)}` is not written out.
- **The omega kernel's Gaussian form** (:eq:`rf-omega-kernel`) is the instrument's, as the point spread's mixture
  is; a non-Gaussian bandwidth or convergence profile would change :eq:`rf-omega-bound`'s numbers, not its form.
- **The Si peaks' tails** within one frame of the Bragg point: a kernel-only fit raises the floor (:eq:`rf-si-tails`),
  and the tail model the fit needs is not chosen here.
- **The Si fit's three-width covariance** for a given set of reflections is :eq:`rf-si-fisher` inverted; its
  conditioning depends on the rings and :math:`\eta` spread (:eq:`rf-omega-identify`), not written out for a typical
  scan.
- **The group rule's bound** (:eq:`rf-group-psf`) is rigorous but weak; a sharper one needs where in a cell the light
  falls.
- **The precision** :math:`\epsilon` and confidence :math:`z` of :eq:`rf-smin` are the maintainer's to set.
- **The system's size** with sub-populations per bin (:eq:`rf-bin-moments`) is set by how many bins each voxel
  lights (:eq:`rf-cost` gives the cost per bin); the count needs a phantom.
- **The background's smooth model** (its form across the detector, and in omega where it must) is not chosen here;
  :eq:`rf-background` only rules out a free slope per region.
- **The beam profile and runout** enter :math:`\matr{G}`; :eq:`rf-centre` bounds how they reach the deformation,
  but their own sizes are estimates (runout about 1 µm).
- **Multi-phase overlaps**: populations of different phases sharing a region add their ray sums like any others;
  nothing more is needed, but nothing is checked.
- **The expansion's order**: the method is first order (:eq:`rf-window`). A second order would add each population's
  second moments, tie its counts to its spread through the beam (:eq:`rf-beam-gauss`), and allow narrower soft boxes.
  It is not used. The widths and the fades follow from the indexer's numbers, with nothing to set.
- **The fade's map**: the fade is defined on the detector, with its width the window's :math:`W` mapped through the
  detector's angular scale at the spot. The map's curvature adds a term of relative order :math:`W` (radians) to the
  second derivative, left out.
- **Each population's extent** :math:`a`: :eq:`rf-window`'s remainder needs it, from the indexer's error and spread,
  an input of the bound like the variance of :eq:`ref-tail`. The doubled widths test it where the window, not the
  beam, sets the remainder.
- **Shared pixels** (:eq:`rec-shared`) are not corrected for: about 1 % of the pixels, where the cut, the binning and
  the noise's correlation are those of a divided pixel. Their layout is known from the detector; the readout's rule
  for dividing a count is not.
- **The mean-omega iteration's convergence** (:eq:`rf-mean-omega`) is local, reported per run, not proved.
- **A beam that is not Gaussian** (a slit-defined flat top, or a focused beam's tails) breaks (A7): the weight and
  its derivatives are then :eq:`int-profile`'s, and its tails' are not modelled.
- **The count** (:eq:`rf-count`) is a necessary condition; the conditioning of a merged domain near it is not derived.
- **Code**. The private implementation in ``anri/refine`` includes the window reader,
  moment equations, linear solves and the joint iteration. The analytic iteration tests
  stationary dty rows with uniform omega spacing, a single Gaussian instrument core, full
  detector support and unit transmission. Its censoring correction uses the indexed pilot,
  with the limitations of :eq:`rf-frozen-loss`. The separate profile comparison fits
  simulation counts including the cut and small groups. Both lack the fade and the bounds
  needed to certify a general scan. Dense normal matrices limit these reference
  implementations to small problems.
