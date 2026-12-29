## The generics 'predict', 'simulate' and 'update' of the 'stats' package are
## re-exported, so that 'rlibkriging::predict(k, ...)' works as in 1.x, where
## the DiceKriging-compat classes exported them through exportMethods().
## Other packages call them that way, e.g. DiceView's sectionview() (#544).

#' @importFrom stats predict
#' @export
stats::predict

#' @importFrom stats simulate
#' @export
stats::simulate

#' @importFrom stats update
#' @export
stats::update
