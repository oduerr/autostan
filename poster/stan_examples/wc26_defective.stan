data {
  int<lower=0> N_train;
  int<lower=0> N_test;
  int<lower=0> J;
  array[N_train] int<lower=1,upper=J> team_train;
  array[N_train] int<lower=1,upper=J> opponent_train;
  array[N_train] int<lower=0,upper=1> home_train;
  array[N_train] int<lower=0,upper=1> host_train;
  array[N_train] int<lower=0> minutes_train;
  array[N_train] int<lower=0> goals_train;
  array[N_test] int<lower=1,upper=J> team_test;
  array[N_test] int<lower=1,upper=J> opponent_test;
  array[N_test] int<lower=0,upper=1> home_test;
  array[N_test] int<lower=0,upper=1> host_test;
  array[N_test] int<lower=0> minutes_test;
  array[N_test] int<lower=0> goals_test;
}

transformed data {
  real log90 = log(90.0);
}

parameters {
  // Count component (NB)
  real alpha;
  real home_effect;
  real host_effect;
  real home_host_interaction;
  vector[J] attack_raw;
  vector[J] defense_raw;
  real<lower=0> sigma_attack;
  real<lower=0> sigma_defense;
  real<lower=0> phi;
  
  // Hurdle: global + team-specific + home + host
  real gamma0;
  real gamma_home;
  real gamma_host;
  vector[J] gamma_team_raw;
  real<lower=0> sigma_gamma_team;
  
  // Dixon-Coles adjustment for low scores
  real rho;
}

transformed parameters {
  vector[J] attack = sigma_attack * attack_raw;
  vector[J] defense = sigma_defense * defense_raw;
  vector[J] gamma_team = sigma_gamma_team * gamma_team_raw;
}

model {
  alpha ~ normal(0, 2);
  home_effect ~ normal(0, 1);
  host_effect ~ normal(0, 1);
  home_host_interaction ~ normal(0, 1);
  attack_raw ~ normal(0, 1);
  defense_raw ~ normal(0, 1);
  sigma_attack ~ exponential(1);
  sigma_defense ~ exponential(1);
  phi ~ exponential(1);
  gamma0 ~ normal(0, 2);
  gamma_home ~ normal(0, 1);
  gamma_host ~ normal(0, 1);
  gamma_team_raw ~ normal(0, 1);
  sigma_gamma_team ~ exponential(1);
  rho ~ normal(0, 0.1);
  
  for (n in 1:N_train) {
    real eta_base = alpha 
                   + home_effect * home_train[n] 
                   + host_effect * host_train[n]
                   + home_host_interaction * home_train[n] * host_train[n]
                   + attack[team_train[n]]
                   - defense[opponent_train[n]];
    
    real logit_hurdle = gamma0 + gamma_home * home_train[n] + gamma_host * host_train[n] + gamma_team[team_train[n]];
    
    if (goals_train[n] == 0) {
      target += log_inv_logit(-logit_hurdle);
    } else {
      real dc_adj = (goals_train[n] == 1) ? rho : 0;
      target += log_inv_logit(logit_hurdle) 
                + neg_binomial_2_log_lpmf(goals_train[n] | eta_base + dc_adj, phi)
                - log1m_exp(neg_binomial_2_log_lpmf(0 | eta_base, phi));
    }
  }
}

generated quantities {
  vector[N_test] log_lik;
  for (n in 1:N_test) {
    real eta_base = alpha 
                   + home_effect * home_test[n] 
                   + host_effect * host_test[n]
                   + home_host_interaction * home_test[n] * host_test[n]
                   + attack[team_test[n]]
                   - defense[opponent_test[n]];
    
    real eta = eta_base + log(minutes_test[n]) - log90;
    
    real logit_hurdle = gamma0 + gamma_home * home_test[n] + gamma_host * host_test[n] + gamma_team[team_test[n]];
    
    real log_p_zero = log_inv_logit(-logit_hurdle);
    real log_p_pos = log_inv_logit(logit_hurdle);
    real log_nb_zero = neg_binomial_2_log_lpmf(0 | eta, phi);
    
    if (goals_test[n] == 0) {
      log_lik[n] = log_sum_exp(log_p_zero, log_p_pos + log_nb_zero - log1m_exp(log_nb_zero));
    } else {
      real dc_adj = (goals_test[n] == 1) ? rho : 0;
      log_lik[n] = log_p_pos + neg_binomial_2_log_lpmf(goals_test[n] | eta + dc_adj, phi) - log1m_exp(log_nb_zero);
    }
  }
}
