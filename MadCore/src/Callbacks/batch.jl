# The objective and the Hessian of one instance, as those of a minimization
_eval_f_signed(cb, x, sense) = sense * eval_f_callback(cb, x)
_eval_lag_hess!(cb, x, l, hess, scale) = eval_lag_hess_callback!(cb, x, l, hess; obj_weight = scale)
