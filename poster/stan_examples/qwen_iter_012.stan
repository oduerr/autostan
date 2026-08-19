data {
  int<lower=0> N_train;
  int<lower=0> N_test;
  vector[N_train] x_coord_train;
  vector[N_test]  x_coord_test;
  vector[N_train] y_coord_train;
  vector[N_test]  y_coord_test;
  array[N_train] int<lower=0> count_train;
  array[N_test]  int<lower=0> count_test;
}

parameters {
  real alpha;
  real beta_x;
  real beta_y;
  // RBF basis coefficients
  vector[64] rbf_coef;  // 8x8 grid of centers
  real<lower=0> rbf_width;  // width of RBF
  real<lower=0> phi;
}

model {
  // Priors
  alpha ~ normal(0, 5);
  beta_x ~ normal(0, 2);
  beta_y ~ normal(0, 2);
  rbf_coef ~ normal(0, 1);
  rbf_width ~ cauchy(0, 2);
  phi ~ gamma(2, 0.1);
  
  // Define RBF centers on an 8x8 grid over [0,12]x[0,12]
  // Centers at approximately 0.75, 2.25, 3.75, 5.25, 6.75, 8.25, 9.75, 11.25
  vector[64] center_x = [0.75, 2.25, 3.75, 5.25, 6.75, 8.25, 9.75, 11.25, 0.75, 2.25, 3.75, 5.25, 6.75, 8.25, 9.75, 11.25, 0.75, 2.25, 3.75, 5.25, 6.75, 8.25, 9.75, 11.25, 0.75, 2.25, 3.75, 5.25, 6.75, 8.25, 9.75, 11.25, 0.75, 2.25, 3.75, 5.25, 6.75, 8.25, 9.75, 11.25, 0.75, 2.25, 3.75, 5.25, 6.75, 8.25, 9.75, 11.25, 0.75, 2.25, 3.75, 5.25, 6.75, 8.25, 9.75, 11.25, 0.75, 2.25, 3.75, 5.25, 6.75, 8.25, 9.75, 11.25]';
  vector[64] center_y = [0.75, 0.75, 0.75, 0.75, 0.75, 0.75, 0.75, 0.75, 2.25, 2.25, 2.25, 2.25, 2.25, 2.25, 2.25, 2.25, 3.75, 3.75, 3.75, 3.75, 3.75, 3.75, 3.75, 3.75, 5.25, 5.25, 5.25, 5.25, 5.25, 5.25, 5.25, 5.25, 6.75, 6.75, 6.75, 6.75, 6.75, 6.75, 6.75, 6.75, 8.25, 8.25, 8.25, 8.25, 8.25, 8.25, 8.25, 8.25, 9.75, 9.75, 9.75, 9.75, 9.75, 9.75, 9.75, 9.75, 11.25, 11.25, 11.25, 11.25, 11.25, 11.25, 11.25, 11.25]';
  
  // Build spatial component using RBF basis
  vector[N_train] spatial = rep_vector(0, N_train);
  for (i in 1:N_train) {
    for (k in 1:64) {
      real d2 = pow(x_coord_train[i] - center_x[k], 2) + pow(y_coord_train[i] - center_y[k], 2);
      spatial[i] += rbf_coef[k] * exp(-d2 / (2 * rbf_width^2));
    }
  }
  
  // Negative Binomial regression
  vector[N_train] lambda = exp(alpha + beta_x * x_coord_train + beta_y * y_coord_train + spatial);
  count_train ~ neg_binomial_2(lambda, phi);
}

generated quantities {
  vector[N_test] log_lik;
  
  // Define RBF centers on an 8x8 grid over [0,12]x[0,12]
  vector[64] center_x = [0.75, 2.25, 3.75, 5.25, 6.75, 8.25, 9.75, 11.25, 0.75, 2.25, 3.75, 5.25, 6.75, 8.25, 9.75, 11.25, 0.75, 2.25, 3.75, 5.25, 6.75, 8.25, 9.75, 11.25, 0.75, 2.25, 3.75, 5.25, 6.75, 8.25, 9.75, 11.25, 0.75, 2.25, 3.75, 5.25, 6.75, 8.25, 9.75, 11.25, 0.75, 2.25, 3.75, 5.25, 6.75, 8.25, 9.75, 11.25, 0.75, 2.25, 3.75, 5.25, 6.75, 8.25, 9.75, 11.25, 0.75, 2.25, 3.75, 5.25, 6.75, 8.25, 9.75, 11.25]';
  vector[64] center_y = [0.75, 0.75, 0.75, 0.75, 0.75, 0.75, 0.75, 0.75, 2.25, 2.25, 2.25, 2.25, 2.25, 2.25, 2.25, 2.25, 3.75, 3.75, 3.75, 3.75, 3.75, 3.75, 3.75, 3.75, 5.25, 5.25, 5.25, 5.25, 5.25, 5.25, 5.25, 5.25, 6.75, 6.75, 6.75, 6.75, 6.75, 6.75, 6.75, 6.75, 8.25, 8.25, 8.25, 8.25, 8.25, 8.25, 8.25, 8.25, 9.75, 9.75, 9.75, 9.75, 9.75, 9.75, 9.75, 9.75, 11.25, 11.25, 11.25, 11.25, 11.25, 11.25, 11.25, 11.25]';
  
  vector[N_test] spatial = rep_vector(0, N_test);
  for (n in 1:N_test) {
    for (k in 1:64) {
      real d2 = pow(x_coord_test[n] - center_x[k], 2) + pow(y_coord_test[n] - center_y[k], 2);
      spatial[n] += rbf_coef[k] * exp(-d2 / (2 * rbf_width^2));
    }
  }
  
  vector[N_test] lambda_test = exp(alpha + beta_x * x_coord_test + beta_y * y_coord_test + spatial);
  for (n in 1:N_test) {
    log_lik[n] = neg_binomial_2_lpmf(count_test[n] | lambda_test[n], phi);
  }
}