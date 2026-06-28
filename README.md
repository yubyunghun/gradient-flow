# gradient-flow

A neural network written from scratch in NumPy, then studied as a dynamical system.

There is no autograd and no ML framework. Backpropagation is derived by hand with the multivariable chain rule. The 218 parameters live in one vector $\theta \in \mathbb{R}^{218}$, so training is a path through $\mathbb{R}^{218}$. Linear algebra, multivariable calculus and differential equations then explain each part of that path: which way it goes, how fast it moves, and when it breaks.

![Loss landscape and the path gradient descent takes through it](figures/03_landscape.png)

| Subject | Where it shows up |
| --- | --- |
| **Multivariable calculus** | backprop as the chain rule on Jacobians · gradient checking with Taylor expansions · gradient fields orthogonal to level sets · Hessians and the second derivative test · quadratic (Taylor) models |
| **Linear algebra** | forward and backward passes as matrix products · SVD/PCA to pick the best 2D slice of $\mathbb{R}^{218}$ · eigendecomposition of the Hessian · condition numbers · change of basis that decouples the dynamics |
| **Differential equations** | gradient descent as forward Euler on $\theta' = -\nabla L$ · RK4 · stability limit $\eta < 2/\lambda_{\max}$ · matrix-exponential solution of linear systems · momentum as a damped oscillator · conserved quantities |

## Quick start

```bash
pip install -e ".[dev]"
pytest                          # 24 tests: gradients, Hessians, ODE orders of accuracy, ...
python experiments/run_all.py   # regenerates every figure in figures/ (~2 min)
```

Each experiment is a standalone script, for example `python experiments/06_stability.py`.

## 1. Backpropagation is the chain rule

Layer $l$ computes $z_l = a_{l-1}W_l + b_l$ and $a_l = \sigma(z_l)$, one row per example. Write $\delta_l = \partial L/\partial z_l$. The chain rule gives every gradient from one backward sweep:

$$
\frac{\partial L}{\partial W_l} = a_{l-1}^{\top}\,\delta_l, \qquad
\frac{\partial L}{\partial b_l} = \mathbf{1}^{\top}\delta_l, \qquad
\delta_{l-1} = \left(\delta_l W_l^{\top}\right) \odot \sigma'(z_{l-1}).
$$

$W_l^\top$ is the Jacobian of $z_l$ with respect to $a_{l-1}$, so backprop is a chain of vector-Jacobian products, evaluated right to left. For softmax with cross-entropy, the output gradient simplifies to $(\mathrm{softmax}(z) - \mathrm{onehot}(y))/n$. The full derivations are in [docs/derivations.md](docs/derivations.md), and the code is in [gradient_flow/mlp.py](gradient_flow/mlp.py).

**Checking it.** By Taylor's theorem, for a unit vector $v$,

$$
\frac{L(\theta+\varepsilon v) - L(\theta-\varepsilon v)}{2\varepsilon} = \nabla L\cdot v + \frac{\varepsilon^2}{6}\,D^3L[v,v,v] + O(\varepsilon^4),
$$

so central differences converge as $O(\varepsilon^2)$ and one-sided differences as $O(\varepsilon)$. Floating-point roundoff adds an error of about $10^{-16}/\varepsilon$. Together these give the V shape below. At the best step size, backprop and finite differences agree to a relative error of $6\times10^{-10}$ over all 218 coordinates.

![Gradient check](figures/02_gradcheck.png)

The network (2-12-12-2, tanh) reaches 98% training accuracy on two moons with full-batch gradient descent:

![Training](figures/01_training.png)

## 2. Seeing a 218-dimensional landscape

The loss can only be drawn on a 2D slice $\theta(a,b) = c + a\,d_1 + b\,d_2$. Which slice should we use?

Stack the training path $\theta_0,\dots,\theta_K$ as the rows of a matrix $M$, subtract the end point, and take the SVD $M = U\Sigma V^\top$. By the Eckart-Young theorem, the top two right singular vectors span the plane that best fits the path in the least-squares sense. Here that plane captures **99.0%** of the path's squared distance. A random plane through the same point, with the filter normalization of Li et al. (2018), captures **1.8%**, because in high dimensions a random direction is almost orthogonal to any fixed one (figure at the top).

On the slice, the restricted function $g(a,b) = L(c + a d_1 + b d_2)$ has, by the chain rule,

$$
\nabla g = \begin{pmatrix} \nabla L\cdot d_1 \\ \nabla L\cdot d_2 \end{pmatrix}, \qquad
\nabla^2 g = D^\top H D, \quad D = [\,d_1\ d_2\,].
$$

So the plane's gradient is the projection of the full gradient, and the plane's Hessian is a $2\times2$ compression of the full one. On the left below, $-\nabla g$ is orthogonal to every level curve. On the right, the second-order Taylor model $g(0) + \nabla g\cdot u + \tfrac12 u^\top D^\top H D\,u$ traces the true level sets near the end point. The eigenvectors of $D^\top H D$ give the axes of its ellipses, and each semi-axis has length $\sqrt{2\Delta/\lambda_i}$.

![Gradient field and Taylor model](figures/04_gradient_field.png)

## 3. Curvature: the Hessian spectrum

The full $218\times218$ Hessian is built one column at a time from Hessian-vector products. Since $H$ is the Jacobian of $\nabla L$, each product is a directional derivative of the gradient:

$$
Hv \approx \frac{\nabla L(\theta+\varepsilon v)-\nabla L(\theta-\varepsilon v)}{2\varepsilon}.
$$

After training, a few sharp directions ($\lambda_{\max} = 4.39$) sit above a large flat bulk. 99 eigenvalues equal the weight-decay constant $10^{-3}$ to within $10^{-5}$: these are directions the data never uses, curved only by the regularizer. Ten eigenvalues are slightly negative (down to $-1.6\times10^{-3}$). By the second derivative test, gradient descent has not reached a strict minimum. It is crawling through a nearly flat saddle region, which matches the gradient norm still being about $10^{-3}$.

The bottom row shows why that matters. On a quadratic with $H = V\Lambda V^\top$, the error in the eigenbasis, $c_k = V^\top(\theta_k - \theta^*)$, evolves one coordinate at a time:

$$
c_{k,i} = (1-\eta\lambda_i)^k\, c_{0,i}.
$$

A step size safe for the sharpest direction leaves the flattest one decaying at rate $1-1/\kappa$, where $\kappa = \lambda_{\max}/\lambda_{\min}$. The number of iterations grows linearly with the condition number.

![Hessian spectrum](figures/05_hessian_spectrum.png)

## Layout

```
gradient_flow/
  mlp.py          MLP on a flat parameter vector, hand-derived backprop
  losses.py       MSE and softmax cross-entropy with their gradients
  objectives.py   shared interface; quadratics, least squares, the 2-parameter linear net
  gradcheck.py    finite-difference gradient checks
  hessian.py      Hessian-vector products, full Hessians, power iteration, 2nd-derivative test
  ode.py          Euler, RK4, gradient-flow and heavy-ball vector fields, closed-form linear flow
  optim.py        gradient descent and heavy-ball momentum, recording full paths
  landscape.py    PCA and filter-normalized planes, loss grids, projected gradients
  data.py         two moons, sine regression, linear data with a chosen condition number
experiments/      01-10, one script per figure
tests/            pytest suite
```

## References

- H. Li, Z. Xu, G. Taylor, C. Studer, T. Goldstein. *Visualizing the Loss Landscape of Neural Nets.* NeurIPS 2018.
