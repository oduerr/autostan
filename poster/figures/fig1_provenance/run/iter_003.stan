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
    real beta;
    real<lower=0> sigma;
    real<lower=2> nu;
}
model {
    alpha ~ normal(0, 10);
    beta ~ normal(0, 10);
    sigma ~ cauchy(0, 5);
    nu ~ gamma(2, 0.1);

    response_train ~ student_t(nu, alpha + beta * predictor_train, sigma);
}
generated quantities {
    vector[N_test] log_lik;
    for (n in 1:N_test) {
        log_lik[n] = student_t_lpdf(response_test[n] | nu, alpha + beta * predictor_test[n], sigma);
    }
}
