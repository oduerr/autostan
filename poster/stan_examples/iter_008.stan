data {
  int<lower=0> N_train;
  int<lower=0> N_test;
  vector[N_train] x_coord_train;
  vector[N_test] x_coord_test;
  vector[N_train] y_coord_train;
  vector[N_test] y_coord_test;
  array[N_train] int<lower=0> count_train;
  array[N_test] int<lower=0> count_test;
}

transformed data {
  int M = 36; // 6x6 grid
  array[M] real grid_pts_x;
  array[M] real grid_pts_y;
  
  int idx = 1;
  for (i in 1:6) {
    for (j in 1:6) {
      grid_pts_x[idx] = 1.0 + (i - 1) * 2.0;
      grid_pts_y[idx] = 1.0 + (j - 1) * 2.0;
      idx += 1;
    }
  }
}

parameters {
  real alpha;
  real beta_x;
  real beta_y;
  real beta_x2;
  real beta_y2;
  real beta_xy;
  real<lower=0> inv_phi;
  vector[M] b;
  real<lower=0> tau;
  real<lower=0.5, upper=5> length_scale;
  real<lower=0, upper=1> theta; // zero-inflation probability
}

transformed parameters {
  real<lower=0> phi = inv(inv_phi);
}

model {
  alpha ~ normal(0, 5);
  beta_x ~ normal(0, 2);
  beta_y ~ normal(0, 2);
  beta_x2 ~ normal(0, 2);
  beta_y2 ~ normal(0, 2);
  beta_xy ~ normal(0, 2);
  inv_phi ~ exponential(1);
  tau ~ exponential(1);
  length_scale ~ lognormal(1, 0.5);
  b ~ normal(0, tau);
  theta ~ beta(1, 5); // prior: zero-inflation probably not too high
  
  {
    vector[N_train] mu = alpha + beta_x * x_coord_train + beta_y * y_coord_train +
                         beta_x2 * square(x_coord_train) + beta_y2 * square(y_coord_train) +
                         beta_xy * (x_coord_train .* y_coord_train);
    for (m in 1:M) {
      for (n in 1:N_train) {
        real dist_sq = square(x_coord_train[n] - grid_pts_x[m]) + square(y_coord_train[n] - grid_pts_y[m]);
        mu[n] += b[m] * exp(-dist_sq / (2 * length_scale * length_scale));
      }
    }
    
    for (n in 1:N_train) {
      if (count_train[n] == 0) {
        target += log_mix(theta, 0, neg_binomial_2_log_lpmf(0 | mu[n], phi));
      } else {
        target += log1m(theta) + neg_binomial_2_log_lpmf(count_train[n] | mu[n], phi);
      }
    }
  }
}

generated quantities {
  vector[N_test] log_lik;
  {
    for (n in 1:N_test) {
      real eta = alpha + beta_x * x_coord_test[n] + beta_y * y_coord_test[n] +
                 beta_x2 * square(x_coord_test[n]) + beta_y2 * square(y_coord_test[n]) +
                 beta_xy * x_coord_test[n] * y_coord_test[n];
      for (m in 1:M) {
        real dist_sq = square(x_coord_test[n] - grid_pts_x[m]) + square(y_coord_test[n] - grid_pts_y[m]);
        eta += b[m] * exp(-dist_sq / (2 * length_scale * length_scale));
      }
      // ZINB log predictive density: mixture of point mass at zero and NegBin
      log_lik[n] = log_mix(theta, 0, neg_binomial_2_log_lpmf(count_test[n] | eta, phi));
    }
  }
}
