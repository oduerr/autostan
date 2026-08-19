data {
  int<lower=0> N_train;
  int<lower=0> N_test;
  int<lower=0> J;
  array[N_train] int<lower=1, upper=J> team_train;
  array[N_train] int<lower=1, upper=J> opponent_train;
  array[N_train] int<lower=0, upper=1> home_train;
  array[N_train] int<lower=0, upper=1> host_train;
  array[N_train] int<lower=0> minutes_train;
  array[N_train] int<lower=0> goals_train;
  array[N_test] int<lower=1, upper=J> team_test;
  array[N_test] int<lower=1, upper=J> opponent_test;
  array[N_test] int<lower=0, upper=1> home_test;
  array[N_test] int<lower=0, upper=1> host_test;
  array[N_test] int<lower=0> minutes_test;
  array[N_test] int<lower=0> goals_test;
}

parameters {
  real alpha;
  vector[J] attack; // attacking strength
  vector[J] defend; // defensive strength (negative = stronger defense)
  real<lower=0> sigma_attack;
  real<lower=0> sigma_defend;
}

model {
  // Priors
  alpha ~ normal(0, 2);
  sigma_attack ~ exponential(1);
  sigma_defend ~ exponential(1);
  attack ~ normal(0, sigma_attack);
  defend ~ normal(0, sigma_defend);
  
  // Likelihood
  for (n in 1:N_train) {
    real log_lambda = alpha + attack[team_train[n]] + defend[opponent_train[n]];
    goals_train[n] ~ poisson(exp(log_lambda));
  }
}

generated quantities {
  vector[N_test] log_lik;
  for (n in 1:N_test) {
    real log_lambda = alpha + attack[team_test[n]] + defend[opponent_test[n]];
    log_lik[n] = poisson_lpmf(goals_test[n] | exp(log_lambda));
  }
}