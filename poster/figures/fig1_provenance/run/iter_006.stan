data {
    int<lower=0> N_train;
    int<lower=0> N_test;
    vector[N_train] predictor_train;
    vector[N_test] predictor_test;
    vector[N_train] response_train;
    vector[N_test] response_test;
}
parameters {
    real alpha;
    real beta1;
    real beta2;
    real beta3;
    real beta4;
    real beta5;
    real<lower=0> sigma;
    real<lower=2> nu;
}
model {
    alpha ~ normal(0, 10);
    beta1 ~ normal(0, 10);
    beta2 ~ normal(0, 10);
    beta3 ~ normal(0, 10);
    beta4 ~ normal(0, 10);
    beta5 ~ normal(0, 10);
    sigma ~ cauchy(0, 5);
    nu ~ gamma(2, 0.1);

    vector[N_train] mu = alpha + beta1 * predictor_train + beta2 * square(predictor_train) + beta3 * pow(predictor_train, 3) + beta4 * pow(predictor_train, 4) + beta5 * pow(predictor_train, 5);
    response_train ~ student_t(nu, mu, sigma);
}
generated quantities {
    vector[N_test] log_lik;
    for (n in 1:N_test) {
        real mu_test = alpha + beta1 * predictor_test[n] + beta2 * square(predictor_test[n]) + beta3 * square(predictor_test[n]) + beta4 * pow(predictor_test[n], 4) + beta5 * pow(predictor_test[n], 5);
        log_lik[n] = student_t_lpdf(response_test[n] | nu, mu_test, sigma);
    }
}
