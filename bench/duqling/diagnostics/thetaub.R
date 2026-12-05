# Theta at the upper bound: one nugget fit per function (n = 500, NSR = 0, rep. 1);
# run with LK_THETA_UPPER_FACTOR=10 (default) and =1000 (README.md, "Gap to rgasp").
suppressMessages({library(duqling);library(rlibkriging)})
for (fn in c("wingweight","oo15","friedman20","onehundred")) {
  p <- quack(fn, verbose=FALSE)$input_dim
  s <- duqling:::get_case_seed(42,500,"LHS",0,fn,1); d <- duqling:::generate_sim_data(s,fn,p,500,0,"LHS",1000,list(),TRUE)
  t <- system.time(k <- Kriging(d$y_train,d$X_train,"matern5_2",regmodel="constant",normalize=TRUE,noise="nugget"))[3]
  pr <- predict(k,d$X_test,TRUE)
  cat(sprintf("UB=%s %-11s t=%5.1fs FVU=%.2e n_theta_at_UB=%d max_theta=%.3g\n", Sys.getenv("LK_THETA_UPPER_FACTOR","10"), fn, t,
      mean((pr$mean-d$y_test)^2)/d$total_var, sum(k$theta() > 0.99*max(k$theta())), max(k$theta())))
}
