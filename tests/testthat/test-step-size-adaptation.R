# The step-size search (dual averaging) restarts when the metric is estimated
# late in warmup. Its iteration counter has to restart too: otherwise the step
# stays near the crude first guess and chains sample far from `target_accept`.

# Mean acceptance after warmup, one value per chain. The model is built before
# mcmc() is called, so that `seed` is the last seed set before sampling.
chain_acceptance <- function(build, seed, warmup, ...) {
  m <- build()
  fit <- suppressMessages(
    mcmc(m, n_samples = 200L, warmup = warmup, chains = 2L, seed = seed,
         verbose = FALSE, ...)
  )
  acc <- attr(fit$draws, "acceptance_rates")
  colMeans(acc[warmup + seq_len(200L), , drop = FALSE])
}

# The target is 0.8. Before the fix the lowest chain of these runs was below 0.5.
test_that("NUTS chains sample near the target acceptance rate", {
  skip_on_cran()
  skip_if_not(torch::torch_is_installed())

  set.seed(7)
  n <- 200L
  x1 <- rnorm(n)
  x2 <- 0.97 * x1 + sqrt(1 - 0.97^2) * rnorm(n)
  y <- x1 + 0.5 * x2 + rnorm(n, 0, 0.5)
  build <- function() {
    reset_gretaR_env()
    b1 <- normal(0, 5)
    b2 <- normal(0, 5)
    s <- half_normal(2)
    eta <- b1 * as_data(x1) + b2 * as_data(x2)
    yd <- as_data(y)
    distribution(yd) <- normal(eta, s)
    model_from_arrays(list(b1, b2, s), likelihood = yd, names = c("b1", "b2", "s"))
  }
  for (metric in c("diag", "dense")) {
    acc <- unlist(lapply(c(2L, 3L), function(seed) {
      chain_acceptance(build, seed, 600L, sampler = "nuts", metric = metric)
    }))
    expect_gt(min(acc), 0.6, label = paste("lowest chain acceptance, NUTS", metric))
  }
})

test_that("HMC chains sample near the target acceptance rate", {
  skip_on_cran()
  skip_if_not(torch::torch_is_installed())

  set.seed(1)
  yv <- rnorm(40, 1, 1)
  build <- function() {
    reset_gretaR_env()
    y <- as_data(yv)
    mu <- normal(0, 5)
    s <- half_normal(5)
    distribution(y) <- normal(mu, s)
    model(mu, s)
  }
  acc <- unlist(lapply(1:3, function(seed) {
    chain_acceptance(build, seed, 300L, sampler = "hmc")
  }))
  expect_gt(min(acc), 0.6, label = "lowest chain acceptance, HMC")
})
