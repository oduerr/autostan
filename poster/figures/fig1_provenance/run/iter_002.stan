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
    real<lower=0> sigma;
}
model {
    alpha ~ normal(0, 10);
    beta1 ~ normal(0, 10);
    beta2 ~ normal(0, 10);
    sigma ~ cauchy(0, 5);

    response_train ~ normal(alpha + beta1 * predictor_train + beta2 * square(predictor_train), sigma);
}
generated quantities {
    vector[N_test] log_lik;
    for (n in 1:N_test) {
        log_lik[n] = normal_lpdf(response_test[n] | alpha + beta1 * predictor_test[n] + beta2 * square(predictor_test[n]), sigma);
    }
}
