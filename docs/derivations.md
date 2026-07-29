# Derivations

These are the calculations behind the code, written out in full. Notation: a batch has $n$ rows. $X$ is $n\times d_0$, and layer $l$ has weights $W_l \in \mathbb{R}^{d_{l-1}\times d_l}$ and bias $b_l \in \mathbb{R}^{d_l}$.

## 1. Backpropagation in matrix form

Forward pass, for $l = 1,\dots,m$:

$$
z_l = a_{l-1}W_l + \mathbf{1}b_l^\top, \qquad a_l = \sigma(z_l)\quad (a_0 = X,\ a_m = z_m).
$$

Define $\delta_l = \partial L/\partial z_l \in \mathbb{R}^{n\times d_l}$. The entry $(z_l)_{ij} = \sum_k (a_{l-1})_{ik}(W_l)_{kj} + (b_l)_j$, so

$$
\frac{\partial L}{\partial (W_l)_{kj}} = \sum_i \frac{\partial L}{\partial (z_l)_{ij}}\,(a_{l-1})_{ik}
\;\Longrightarrow\;
\frac{\partial L}{\partial W_l} = a_{l-1}^\top\delta_l,
\qquad
\frac{\partial L}{\partial b_l} = \delta_l^\top \mathbf{1}.
$$

To pass $\delta$ back through layer $l$: $(z_l)_{ij}$ depends on $(a_{l-1})_{ik}$ through $(W_l)_{kj}$, and $(a_{l-1})_{ik} = \sigma((z_{l-1})_{ik})$, so

$$
\frac{\partial L}{\partial (z_{l-1})_{ik}} = \sigma'((z_{l-1})_{ik})\sum_j (\delta_l)_{ij}(W_l)_{kj}
\;\Longrightarrow\;
\delta_{l-1} = (\delta_l W_l^\top)\odot\sigma'(z_{l-1}).
$$

For tanh, $\sigma' = 1-\sigma^2$, so the derivative comes from the stored activations and $z$ is not needed again.

## 2. Softmax cross-entropy

With $p_i = \mathrm{softmax}(z_i)$ and $L = -\frac1n\sum_i \log p_{i,y_i}$:

$$
\log p_{i,c} = z_{i,c} - \log\sum_k e^{z_{i,k}}, \qquad
\frac{\partial \log p_{i,y_i}}{\partial z_{i,c}} = [c = y_i] - p_{i,c},
$$

so $\partial L/\partial z = (p - Y)/n$, where $Y$ is the one-hot label matrix. Subtracting $\max_k z_{i,k}$ from each row leaves $p$ unchanged and keeps the exponentials from overflowing.

## 3. Finite-difference error

Taylor's theorem along a unit vector $v$ gives $\phi(\varepsilon) = L(\theta+\varepsilon v) = \phi(0) + \varepsilon\phi'(0) + \tfrac{\varepsilon^2}{2}\phi''(0) + \tfrac{\varepsilon^3}{6}\phi'''(0) + \dots$ So:

- forward difference: $\dfrac{\phi(\varepsilon)-\phi(0)}{\varepsilon} = \phi'(0) + \tfrac{\varepsilon}{2}\phi''(0) + \dots$, an error of $O(\varepsilon)$;
- central difference: $\dfrac{\phi(\varepsilon)-\phi(-\varepsilon)}{2\varepsilon} = \phi'(0) + \tfrac{\varepsilon^2}{6}\phi'''(0) + \dots$, an error of $O(\varepsilon^2)$.

Each evaluation of $L$ carries a relative rounding error of about $u \approx 10^{-16}$, which the division by $\varepsilon$ amplifies into $O(u/\varepsilon)$. Minimizing $\varepsilon^2 + u/\varepsilon$ gives a best step of $\varepsilon \approx u^{1/3} \approx 10^{-5}$ for central differences. For forward differences, minimizing $\varepsilon + u/\varepsilon$ gives $\varepsilon \approx u^{1/2} \approx 10^{-8}$. Both match the minima in `figures/02_gradcheck.png`.

## 4. Euler stability on a quadratic

For $L = \tfrac12(\theta-\theta^*)^\top H(\theta-\theta^*)$ with $H = V\Lambda V^\top$, gradient descent gives $e_{k+1} = (I-\eta H)e_k$. Since $I - \eta H = V(I-\eta\Lambda)V^\top$,

$$
e_k = V(I-\eta\Lambda)^kV^\top e_0, \qquad \lVert e_k\rVert \to 0 \iff |1-\eta\lambda_i| < 1\ \ \forall i \iff 0 < \eta < 2/\lambda_{\max}
$$

(assuming $H \succ 0$). The best fixed step minimizes $\max_i|1-\eta\lambda_i|$, which happens at $\eta = 2/(\lambda_{\max}+\lambda_{\min})$ and gives the rate $(\kappa-1)/(\kappa+1)$.

## 5. Heavy ball as a discretized oscillator

Write $\theta'' + \gamma\theta' + \nabla L = 0$ as a first-order system with $v = \theta'$, and take a semi-implicit Euler step of size $h$:

$$
v_{k+1} = v_k - h(\gamma v_k + \nabla L(\theta_k)), \qquad \theta_{k+1} = \theta_k + h\,v_{k+1}.
$$

Substituting $\tilde v_k = h v_k$ gives $\tilde v_{k+1} = (1-\gamma h)\tilde v_k - h^2\nabla L(\theta_k)$. This is heavy ball with $\beta = 1-\gamma h$ and $\eta = h^2$.

On one eigen-direction, the iteration $x_{k+1} = x_k + \beta(x_k - x_{k-1}) - \eta\lambda x_k$ has characteristic polynomial

$$
z^2 - (1+\beta-\eta\lambda)z + \beta = 0.
$$

The two roots multiply to $\beta$. They coincide (critical damping) when $(1+\beta-\eta\lambda)^2 = 4\beta$, that is $\beta = (1-\sqrt{\eta\lambda})^2$, and then both have modulus $\sqrt\beta = 1-\sqrt{\eta\lambda}$. With $\eta = 1/\lambda_{\max}$ and $\lambda = \lambda_{\min}$, the rate is $1-1/\sqrt\kappa$, compared with $1-1/\kappa$ for plain gradient descent.

## 6. Conservation in the two-parameter linear network

For $L = \tfrac12(w_1w_2-1)^2$ with $r = w_1w_2-1$, we have $\nabla L = r\,(w_2, w_1)$.

**Flow.** $\frac{d}{dt}(w_1^2-w_2^2) = 2w_1\dot w_1 - 2w_2\dot w_2 = -2rw_1w_2 + 2rw_1w_2 = 0.$

**Gradient descent.** $w_1' = w_1 - \eta rw_2$ and $w_2' = w_2 - \eta rw_1$, so

$$
w_1'^2 - w_2'^2 = (w_1^2 - w_2^2) - 2\eta r(w_1w_2 - w_2w_1) + \eta^2r^2(w_2^2 - w_1^2) = (1-\eta^2r^2)(w_1^2-w_2^2).
$$

The invariant shrinks by a factor of $1-\eta^2r^2$ per step, which is an $O(\eta^2)$ change per step. Over a fixed time $T = k\eta$, those changes add up to $O(\eta)$.

**Hessian.**

$$
\nabla^2L = \begin{pmatrix} w_2^2 & 2w_1w_2-1 \\ 2w_1w_2-1 & w_1^2\end{pmatrix}.
$$

At the origin this is $\begin{pmatrix}0&-1\\-1&0\end{pmatrix}$, with eigenvalues $\pm1$: a saddle. On $w_1w_2 = 1$ it becomes $\begin{pmatrix}w_2^2&1\\1&w_1^2\end{pmatrix}$, with determinant $w_1^2w_2^2 - 1 = 0$ and trace $w_1^2+w_2^2$. So the eigenvalues are $0$ and $w_1^2+w_2^2$.

## 7. SGD near a minimum: the Lyapunov equation

Let $e_k = \theta_k - \theta^*$ and linearize the gradient, $\nabla L(\theta_k) \approx He_k$. SGD gives

$$
e_{k+1} = (I-\eta H)e_k - \eta\xi_k, \qquad \mathbb{E}\,\xi_k = 0,\quad \mathrm{Cov}(\xi_k) = S = \Sigma/B,
$$

with $\xi_k$ independent of $e_k$. Taking covariances, $C_{k+1} = (I-\eta H)C_k(I-\eta H) + \eta^2S$. A stationary $C$ satisfies

$$
C = (I-\eta H)C(I-\eta H) + \eta^2 S \iff HC + CH - \eta HCH = \eta S.
$$

With $H = V\Lambda V^\top$, set $\tilde C = V^\top CV$ and $\tilde S = V^\top SV$. Because $\Lambda$ is diagonal, entry $(i,j)$ of the equation involves only $\tilde C_{ij}$:

$$
\tilde C_{ij}\left(\lambda_i + \lambda_j - \eta\lambda_i\lambda_j\right) = \eta\tilde S_{ij}
\quad\Longrightarrow\quad
\tilde C_{ij} = \frac{\eta\,\tilde S_{ij}}{\lambda_i+\lambda_j-\eta\lambda_i\lambda_j}.
$$

The denominator equals $\big(1-(1-\eta\lambda_i)(1-\eta\lambda_j)\big)/\eta$, which stays positive exactly when GD is stable, i.e. $\eta < 2/\lambda_{\max}$.

**Excess loss.** With $L - L^* \approx \tfrac12e^\top He$, we get $\mathbb{E}[L-L^*] = \tfrac12\mathrm{tr}(HC)$. Take the trace of $HC + CH = \eta S$ (dropping the $O(\eta^2)$ term) and use $\mathrm{tr}(CH) = \mathrm{tr}(HC)$:

$$
2\,\mathrm{tr}(HC) = \eta\,\mathrm{tr}\,S \quad\Longrightarrow\quad \mathbb{E}[L-L^*] = \frac{\eta\,\mathrm{tr}\,S}{4} = \frac{\eta\,\mathrm{tr}\,\Sigma}{4B}.
$$

**Why $\Sigma/B$.** Draw $B$ indices independently and uniformly from $n$ examples. The minibatch gradient is the mean of $B$ i.i.d. per-example gradients $g_{i}$, each with mean $\nabla L$ and covariance $\Sigma = \frac1n\sum_i (g_i-\nabla L)(g_i-\nabla L)^\top$, so its covariance is $\Sigma/B$. (Weight decay adds the same $\lambda\theta$ to every $g_i$ and does not change $\Sigma$.)

## 8. Newton's method converges quadratically

Let $\nabla L(\theta^*) = 0$ with $H^* = \nabla^2L(\theta^*)$ invertible, and assume $\nabla^2 L$ is Lipschitz with constant $M$ near $\theta^*$. With $e_k = \theta_k-\theta^*$, Taylor's theorem with integral remainder gives

$$
\nabla L(\theta_k) = \int_0^1 \nabla^2L(\theta^* + te_k)\,e_k\,dt = H_k e_k - \int_0^1\big(H_k - \nabla^2L(\theta^*+te_k)\big)e_k\,dt,
$$

where $H_k = \nabla^2L(\theta_k)$. The Newton step sets $e_{k+1} = e_k - H_k^{-1}\nabla L(\theta_k)$, so

$$
e_{k+1} = H_k^{-1}\int_0^1\big(H_k - \nabla^2L(\theta^*+te_k)\big)e_k\,dt,
\qquad
\lVert e_{k+1}\rVert \le \lVert H_k^{-1}\rVert\, M\lVert e_k\rVert^2\int_0^1(1-t)\,dt = \frac{M\lVert H_k^{-1}\rVert}{2}\lVert e_k\rVert^2 .
$$

The error is squared at every step, so the number of correct digits doubles. Two things break this on the network:

- if $H$ has a negative eigenvalue, the step $-H^{-1}\nabla L$ moves *uphill* along that eigenvector and can converge to a saddle;
- if $H$ has eigenvalues near zero, $\lVert H^{-1}\rVert$ is huge and the step overshoots.

Saddle-free Newton replaces $\lambda_i$ with $|\lambda_i| + \delta$, which fixes both. It also gives up the quadratic convergence guarantee.
