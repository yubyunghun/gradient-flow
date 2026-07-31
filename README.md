# gradient-flow

A neural network written from scratch in NumPy, then studied as a dynamical system.

There is no autograd and no ML framework. Backpropagation is derived by hand with the multivariable chain rule. The 218 parameters live in one vector $\theta \in \mathbb{R}^{218}$, so training is a path through $\mathbb{R}^{218}$. Linear algebra, multivariable calculus and differential equations then explain each part of that path: which way it goes, how fast it moves, and when it breaks.

![Gradient descent moving across the loss landscape](figures/training.gif)

| Subject | Where it shows up |
| --- | --- |
| **Multivariable calculus** | backprop as the chain rule on Jacobians · gradient checking with Taylor expansions · gradient fields orthogonal to level sets · Hessians and the second derivative test · quadratic (Taylor) models and Newton's method |
| **Linear algebra** | forward and backward passes as matrix products · SVD/PCA to pick the best 2D slice of $\mathbb{R}^{218}$ · eigendecomposition of the Hessian · condition numbers · change of basis that decouples the dynamics · Lyapunov equations solved in an eigenbasis |
| **Differential equations** | gradient descent as forward Euler on $\theta' = -\nabla L$ · RK4 · stability limit $\eta < 2/\lambda_{\max}$ · matrix-exponential solution of linear systems · momentum as a damped oscillator · conserved quantities · SGD as a stochastic differential equation |

## Quick start

```bash
pip install -e ".[dev]"
pytest                          # 32 tests: gradients, Hessians, ODE orders of accuracy, SGD noise, ...
python experiments/run_all.py   # regenerates every figure in figures/ (~3 min)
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

Stack the training path $\theta_0,\dots,\theta_K$ as the rows of a matrix $M$, subtract the end point, and take the SVD $M = U\Sigma V^\top$. By the Eckart-Young theorem, the top two right singular vectors span the plane that best fits the path in the least-squares sense. Here that plane captures **99.0%** of the path's squared distance. A random plane through the same point, with the filter normalization of Li et al. (2018), captures **1.8%**, because in high dimensions a random direction is almost orthogonal to any fixed one.

![Loss landscape and the path gradient descent takes through it](figures/03_landscape.png)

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

## 4. Gradient descent is Euler's method

Training follows the **gradient flow** ODE

$$
\frac{d\theta}{dt} = -\nabla L(\theta).
$$

One gradient descent step, $\theta_{k+1} = \theta_k - \eta\nabla L(\theta_k)$, is exactly one forward Euler step with $h = \eta$. To check this on the real network, I solved the flow with RK4 at $h = 0.005$ and measured how far each method lands at $t = 40$. The measured orders of accuracy are **1.03** for gradient descent (Euler, theory: 1) and **4.03** for RK4 (theory: 4). With small learning rates, the gradient-descent paths sit on the continuous trajectory.

![Euler vs RK4](figures/07_euler_vs_rk4.png)

## 5. Stability: why $\eta < 2/\lambda_{\max}$

Linearize the flow at a minimum: $e = \theta - \theta^*$ satisfies $e' = -He$, so $e(t) = e^{-Ht}e(0)$, which always decays. Euler instead gives $e_{k+1} = (I - \eta H)e_k$, which decays only if the spectral radius $\max_i|1-\eta\lambda_i| < 1$:

$$
\eta < \frac{2}{\lambda_{\max}}.
$$

Panels (a) and (b) show this on a quadratic. Panels (c) and (d) show it in the network, where something more interesting happens. With $\eta = 0.5$, the threshold is $2/\eta = 4$. The sharpness $\lambda_{\max}(\theta_k)$ **rises during training** and crosses 4 around step 840. The component along the top eigenvector then grows geometrically, a straight line on the log plot. The loss spikes at step 1340. Gradient descent never converges after that: it settles into a period-2 orbit, flipping sign along $v_{\max}$ on 100% of steps. Second differences $\theta_{k+1}-2\theta_k+\theta_{k-1}$ isolate the oscillation from the slow downhill drift. This is the "edge of stability" behavior described by Cohen et al. (2021).

![Stability](figures/06_stability.png)

## 6. An exact solution: the matrix exponential

For least squares, $L(w) = \frac{1}{2n}\lVert Xw-y\rVert^2$, the gradient is $H(w-w^*)$ with $H = X^\top X/n$. The flow is then a linear ODE with constant coefficients, and it can be solved exactly:

$$
w(t) = w^* + e^{-Ht}(w_0 - w^*), \qquad e^{-Ht} = V\,\mathrm{diag}\!\left(e^{-\lambda_i t}\right)V^\top.
$$

Each eigen-direction relaxes independently with time constant $1/\lambda_i$, so the path first loses its $v_{\max}$ component and then slides along $v_{\min}$. The closed form gives a ground truth for the solvers. Gradient-descent iterates match $(I-\eta H)^k$ to $4\times10^{-16}$, and RK4 tracks $e^{-Ht}$ to $10^{-7}$.

![Closed form](figures/09_linear_closed_form.png)

## 7. Momentum is a damped oscillator

Heavy-ball momentum, $v_{k+1} = \beta v_k - \eta\nabla L(\theta_k)$ and $\theta_{k+1} = \theta_k + v_{k+1}$, discretizes the second-order ODE

$$
\theta'' + \gamma\,\theta' + \nabla L(\theta) = 0, \qquad \eta = h^2,\quad \beta = 1-\gamma h.
$$

On a quadratic, each eigen-direction is the scalar oscillator $x'' + \gamma x' + \lambda x = 0$, with characteristic roots $r = \tfrac12\left(-\gamma \pm \sqrt{\gamma^2 - 4\lambda}\right)$. That gives three regimes: underdamped ($\gamma < 2\sqrt\lambda$), critical ($\gamma = 2\sqrt\lambda$) and overdamped ($\gamma > 2\sqrt\lambda$). Choosing $\beta = (1-\sqrt{\eta\lambda_{\min}})^2 = 0.81$ critically damps the slowest direction ($\gamma = 0.60$ vs $2\sqrt{\lambda_{\min}} = 0.63$). This improves the convergence rate from $1-1/\kappa$ to about $1-1/\sqrt\kappa$. At $\kappa = 100$, that's the difference between $10^{-2}$ and $10^{-12}$ after 150 steps.

![Momentum](figures/08_momentum.png)

## 8. Saddles, valleys and a conserved quantity

The smallest deep network, $L(w_1,w_2) = \tfrac12(w_1w_2-1)^2$, has:

- a **saddle** at the origin, where the Hessian $\begin{pmatrix}0&-1\\-1&0\end{pmatrix}$ has eigenvalues $\pm1$;
- a **valley of minima** along $w_1w_2 = 1$, where the eigenvalues are $0$ and $w_1^2+w_2^2$. The zero eigenvalue points along the valley, so the second derivative test is inconclusive there.

The gradient flow also conserves a quantity. With $r = w_1w_2-1$,

$$
\frac{d}{dt}\left(w_1^2 - w_2^2\right) = 2w_1(-rw_2) - 2w_2(-rw_1) = 0,
$$

so every trajectory rides its own hyperbola $w_1^2 - w_2^2 = \text{const}$. RK4 preserves it to $2\times10^{-8}$. Gradient descent changes it by $\eta^2r^2(w_2^2-w_1^2)$ each step, so the total drift is $O(\eta)$.

![Saddle](figures/10_saddle.png)

## 9. SGD is a stochastic differential equation

A minibatch gradient is the full gradient plus noise, $g = \nabla L + \xi$, where $\mathrm{Cov}(\xi) = \Sigma/B$ and $\Sigma$ is the covariance of the per-example gradients. (Sampling with replacement makes this exact.) One SGD step, $\theta_{k+1} = \theta_k - \eta\nabla L(\theta_k) - \eta\xi_k$, is then the Euler-Maruyama scheme with time step $\eta$ for

$$
d\theta = -\nabla L(\theta)\,dt + \sqrt{\eta\,\Sigma/B}\;dW_t .
$$

Near a minimum the drift is $-H(\theta-\theta^*)$, which makes this an Ornstein-Uhlenbeck process. SGD never settles. It fluctuates around $\theta^*$ with a stationary covariance $C$ that solves a **Lyapunov equation**:

$$
C = (I-\eta H)\,C\,(I-\eta H) + \frac{\eta^2}{B}\Sigma
\quad\xrightarrow{\ \eta\to0\ }\quad
HC + CH = \frac{\eta}{B}\Sigma .
$$

In the eigenbasis of $H$ this equation decouples entry by entry, $\tilde C_{ij} = \eta\tilde\Sigma_{ij}/\big(B(\lambda_i+\lambda_j)\big)$. Panel (a) checks the cloud of iterates against the predicted ellipses. Taking the trace of the continuous equation gives the average excess loss, and the Hessian cancels:

$$
\mathbb{E}[L] - L^* = \tfrac12\,\mathrm{tr}(HC) = \frac{\eta\,\mathrm{tr}\,\Sigma}{4B}.
$$

On the network, the measured noise floor follows this line over an 8× range of $\eta/B$, within a factor of 0.85–1.3. That's close for a model that is only locally quadratic. Halving the learning rate and doubling the batch size have the same effect on where SGD ends up.

![SGD noise](figures/11_sgd_noise.png)

## 10. Newton's method: dividing by the curvature

Gradient descent uses one step size for every direction, which is why the condition number sets its speed. Newton's method instead minimizes the quadratic Taylor model, which means solving the linear system $H p = -\nabla L$. In the eigenbasis of $H$ the solve becomes a division, $p_i = -g_i/\lambda_i$, so each direction is rescaled by its own curvature and $\kappa$ drops out.

- **(a)** On L2-regularized logistic regression, which is strongly convex, the gradient norm goes $10^{-2}, 10^{-3}, 5\times10^{-6}, 10^{-10}, 10^{-17}$. Near the solution the number of correct digits roughly doubles each step (quadratic convergence).
- **(b)** The model's critical point need not be a minimum. On $L = \tfrac12(w_1w_2-1)^2$, plain Newton converges to the **saddle** from 60% of starting points in $[-2,2]^2$. Saddle-free Newton (Dauphin et al., 2014) divides by $|\lambda_i|$ instead, so negative curvature becomes a reason to move away.
- **(c)** On the network, plain Newton diverges because the Hessian has negative and nearly zero eigenvalues (section 3). Damped saddle-free Newton beats gradient descent's final loss after 6 iterations. But each iteration builds and diagonalizes a $218\times218$ Hessian at a cost of 436 gradient evaluations, so it wins on iterations, not on compute. That trade-off is why large networks are trained with first-order methods.

![Newton's method](figures/12_newton.png)

## Layout

```
gradient_flow/
  mlp.py          MLP on a flat parameter vector, hand-derived backprop, minibatch gradients
  losses.py       MSE and softmax cross-entropy with their gradients
  objectives.py   shared interface; quadratics, least squares, the 2-parameter linear net
  gradcheck.py    finite-difference gradient checks
  hessian.py      Hessian-vector products, full Hessians, power iteration, 2nd-derivative test
  ode.py          Euler, RK4, Euler-Maruyama, gradient-flow and heavy-ball fields, closed forms, Lyapunov
  optim.py        gradient descent, SGD, heavy-ball momentum, (saddle-free) Newton
  landscape.py    PCA and filter-normalized planes, loss grids, projected gradients
  data.py         two moons, sine regression, linear data with a chosen condition number
experiments/      01-12 one script per figure, 13 renders the animation
tests/            pytest suite
docs/             longer derivations
```

## References

- H. Li, Z. Xu, G. Taylor, C. Studer, T. Goldstein. *Visualizing the Loss Landscape of Neural Nets.* NeurIPS 2018.
- J. Cohen, S. Kaur, Y. Li, J. Z. Kolter, A. Talwalkar. *Gradient Descent on Neural Networks Typically Occurs at the Edge of Stability.* ICLR 2021.
- B. T. Polyak. *Some methods of speeding up the convergence of iteration methods.* 1964.
- S. Du, W. Hu, J. Lee. *Algorithmic Regularization in Learning Deep Homogeneous Models: Layers are Automatically Balanced.* NeurIPS 2018.
- A. Saxe, J. McClelland, S. Ganguli. *Exact solutions to the nonlinear dynamics of learning in deep linear neural networks.* ICLR 2014.
- S. Mandt, M. Hoffman, D. Blei. *Stochastic Gradient Descent as Approximate Bayesian Inference.* JMLR 2017.
- Y. Dauphin, R. Pascanu, C. Gulcehre, K. Cho, S. Ganguli, Y. Bengio. *Identifying and attacking the saddle point problem in high-dimensional non-convex optimization.* NeurIPS 2014.

## License

MIT. See [LICENSE](LICENSE).
