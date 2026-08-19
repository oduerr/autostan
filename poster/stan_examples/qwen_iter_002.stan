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
  real beta0;
  real beta_x;
  real beta_y;
}
model {
  beta0 ~ normal(0, 10);
  beta_x ~ normal(0, 5);
  beta_y ~ normal(0, 5);
  
  vector[N_train] lambda = exp(beta0 + beta_x * x_coord_train + beta_y * y_coord_train);
  count_train ~ poisson(lambda);
}
generated quantities {
  vector[N_test] log_lik;
  vector[N_test] lambda_test = exp(beta0 + beta_x * x_coord_test + beta_y * y_coord_test);
  for (n in 1:N_test) {
    log_lik[n] = poisson_lpmf(count_test[n] | lambda_test[n]);
  }
}