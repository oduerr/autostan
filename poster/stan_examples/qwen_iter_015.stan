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
  vector[81] rbf_coef;  // 9x9 grid of centers
  real<lower=0> rbf_width;  // width of RBF
  real<lower=0> phi;
}

model {
  // Priors
  alpha ~ normal(0, 5);
  beta_x ~ normal(0, 2);
  beta_y ~ normal(0, 2);
  rbf_coef ~ normal(0, 1);
  rbf_width ~ normal(1.5, 0.5);  // tighter prior to prevent very small widths
  phi ~ gamma(2, 0.1);
  
  // Define RBF centers on a 9x9 grid over [0,12]x[0,12]
  // Centers at approximately 0.67, 2, 3.33, 4.67, 6, 7.33, 8.67, 10, 11.33
  vector[9] cx = [0.67, 2, 3.33, 4.67, 6, 7.33, 8.67, 10, 11.33]';
  vector[9] cy = [0.67, 2, 3.33, 4.67, 6, 7.33, 8.67, 10, 11.33]';
  
  // Build spatial component using RBF basis
  vector[N_train] spatial = rep_vector(0, N_train);
  for (i in 1:N_train) {
    for (j in 1:9) {
      for (k in 1:9) {
        int idx = (j-1) * 9 + k;
        real d2 = pow(x_coord_train[i] - cx[j], 2) + pow(y_coord_train[i] - cy[k], 2);
        spatial[i] += rbf_coef[idx] * exp(-d2 / (2 * rbf_width^2));
      }
    }
  }
  
  // Negative Binomial regression
  vector[N_train] lambda = exp(alpha + beta_x * x_coord_train + beta_y * y_coord_train + spatial);
  count_train ~ neg_binomial_2(lambda, phi);
}

generated quantities {
  vector[N_test] log_lik;
  
  // Define RBF centers on a 9x9 grid over [0,12]x[0,12]
  vector[9] cx = [0.67, 2, 3.33, 4.67, 6, 7.33, 8.67, 10, 11.33]';
  vector[9] cy = [0.67, 2, 3.33, 4.67, 6, 7.33, 8.67, 10, 11.33]';
  
  vector[N_test] spatial = rep_vector(0, N_test);
  for (n in 1:N_test) {
    for (j in 1:9) {
      for (k in 1:9) {
        int idx = (j-1) * 9 + k;
        real d2 = pow(x_coord_test[n] - cx[j], 2) + pow(y_coord_test[n] - cy[k], 2);
        spatial[n] += rbf_coef[idx] * exp(-d2 / (2 * rbf_width^2));
      }
    }
  }
  
  vector[N_test] lambda_test = exp(alpha + beta_x * x_coord_test + beta_y * y_coord_test + spatial);
  for (n in 1:N_test) {
    log_lik[n] = neg_binomial_2_lpmf(count_test[n] | lambda_test[n], phi);
  }
}