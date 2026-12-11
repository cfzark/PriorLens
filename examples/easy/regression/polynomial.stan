data {
  int<lower=0> N;
  vector[N] x;
  vector[N] y;
  real<lower=0> sigma;
  vector[4] prior_loc;
  vector<lower=0>[4] prior_sd;
}
parameters { vector[4] beta; }
model {
  beta ~ normal(prior_loc, prior_sd);
  for (i in 1:N)
    y[i] ~ normal(beta[1] + x[i]*(beta[2] + x[i]*(beta[3] + x[i]*beta[4])), sigma);
}
generated quantities {
  vector[N] y_rep;
  for (i in 1:N)
    y_rep[i] = normal_rng(beta[1] + x[i]*(beta[2] + x[i]*(beta[3] + x[i]*beta[4])), sigma);
}
