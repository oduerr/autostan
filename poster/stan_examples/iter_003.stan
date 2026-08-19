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
  array[N_train] vector[2] train_locs;
  array[N_test] vector[2] test_locs;
  for (n in 1:N_train) {
    train_locs[n] = [x_coord_train[n], y_coord_train[n]]';
  }
  for (n in 1:N_test) {
    test_locs[n] = [x_coord_test[n], y_coord_test[n]]';
  }
}

parameters {
  real alpha;
  real beta_x;
  real beta_y;
  real<lower=0> inv_phi;
  real<lower=0> gp_sigma;
  real<lower=0> gp_rho;
  vector[N_train] eta;
}

transformed parameters {
  real<lower=0> phi = inv(inv_phi);
}

model {
  matrix[N_train, N_train] K = gp_exp_quad_cov(train_locs, gp_sigma, gp_rho);
  matrix[N_train, N_train] L;
  
  for (n in 1:N_train)
    K[n, n] += 1e-8;
  
  L = cholesky_decompose(K);
  
  alpha ~ normal(0, 5);
  beta_x ~ normal(0, 2);
  beta_y ~ normal(0, 2);
  inv_phi ~ exponential(1);
  gp_sigma ~ exponential(1);
  gp_rho ~ lognormal(1, 1);
  
  eta ~ multi_normal_cholesky(rep_vector(0, N_train), L);
  
  count_train ~ neg_binomial_2_log(alpha + beta_x * x_coord_train + beta_y * y_coord_train + eta, phi);
}

generated quantities {
  vector[N_test] log_lik;
  {
    matrix[N_train, N_train] K = gp_exp_quad_cov(train_locs, gp_sigma, gp_rho);
    matrix[N_train, N_test] K_pt = gp_exp_quad_cov(train_locs, test_locs, gp_sigma, gp_rho);
    
    for (n in 1:N_train)
      K[n, n] += 1e-8;
    
    matrix[N_train, N_train] L = cholesky_decompose(K);
    
    vector[N_train] v = mdivide_left_tri_low(L, eta);
    vector[N_train] w = mdivide_left_tri_low(L', v);
    vector[N_test] gp_pred = K_pt' * w;
    
    for (n in 1:N_test) {
      real eta_test = alpha + beta_x * x_coord_test[n] + beta_y * y_coord_test[n] + gp_pred[n];
      log_lik[n] = neg_binomial_2_log_lpmf(count_test[n] | eta_test, phi);
    }
  }
}
