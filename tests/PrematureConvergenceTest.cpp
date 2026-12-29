// clang-format off
// Must be first
#define CATCH_CONFIG_MAIN
#include "libKriging/utils/lk_armadillo.hpp"

#include <catch2/catch.hpp>
#include "libKriging/Kriging.hpp"
#include "libKriging/Optim.hpp"
#include <cmath>
#include <string>
// clang-format on

/**
 * @file PrematureConvergenceTest.cpp
 * @brief Kriging fit resumed after a premature L-BFGS-B stop (#534).
 *
 * L-BFGS-B stops when an iteration lowers the objective by less than
 * factr * epsmch relative to it (Optim::objective_rel_tolerance). On the
 * ishigami function (n = 60, the data of the gallery notebook
 * objectives-LL-LOO-LMP-gradients_Kriging_python, seed 2), the LMP run from
 * the start below follows a valley that is flat in theta3 and stopped on that
 * test at theta = (0.132, 0.072, 2.45), LMP = -196.09, with a gradient
 * (24.4, 39.2, -0.04): moving theta1 or theta2 by 10 % improves the LMP. The
 * fit now resumes such a run from the point reached while the projected
 * gradient is large: it reaches the optimum (0.186, 0.130, 0.813),
 * LMP = -193.98.
 */

namespace {

struct RestoreMaxRestart {
  int value = Optim::get_max_restart();
  ~RestoreMaxRestart() { Optim::set_max_restart(value); }
};

// design.dataset(TESTS["ishigami"], 60, seed=2) of the gallery: optimized LHS on [0, 1]^3
const arma::mat X_ishigami = {{0.18363527761341503, 0.37857612324101175, 0.3383008420602335},
                              {0.8818014009644151, 0.3425566087418243, 0.10143760265176636},
                              {0.5575218104001501, 0.36258899840512276, 0.8566032413789594},
                              {0.9816549399663587, 0.5572955722869929, 0.3838702528306045},
                              {0.8261228201532536, 0.6663348208527097, 0.25528225296150625},
                              {0.6057094497520734, 0.8184626648338893, 0.49295358877883116},
                              {0.65644453872516, 0.7048249069063931, 0.8888551540241638},
                              {0.12481556710717372, 0.16710535383824626, 0.8152180649975375},
                              {0.3551200754304739, 0.1070922250352839, 0.03679248159909258},
                              {0.05416005676061207, 0.5022171172743075, 0.9982576073594509},
                              {0.027682910422511496, 0.7598800940253398, 0.09673050146719547},
                              {0.8361773979032237, 0.13031322956281688, 0.4422400948079709},
                              {0.49399837445389855, 0.2734426080374016, 0.3701040764096957},
                              {0.2760302305640146, 0.6005427341251054, 0.7564380510266235},
                              {0.8117308333369377, 0.31788055107664015, 0.5564228675141474},
                              {0.5727802600120981, 0.09570302204062094, 0.7010442809378505},
                              {0.9635866219261686, 0.9160232645013172, 0.6449616105615023},
                              {0.32572615631864077, 0.8593249246875218, 0.31862178911928835},
                              {0.3102484144253197, 0.13514650984165702, 0.9628895656106811},
                              {0.2173021673633654, 0.7258235910741373, 0.026557626705407726},
                              {0.04918311017394847, 0.25504461092490693, 0.651506116498593},
                              {0.7051828810475238, 0.5721783783570913, 0.5694500505968597},
                              {0.46720503362188637, 0.01410814179106626, 0.30852502378193386},
                              {0.7268062527819996, 0.6415997586266401, 0.0053364756419236065},
                              {0.008833901996559552, 0.07422021699699487, 0.4730454643882453},
                              {0.4406770468742521, 0.470488996175267, 0.16559959614459363},
                              {0.9147894524148115, 0.04074838868503558, 0.8224816102461923},
                              {0.14563979776251137, 0.3092355020097465, 0.13642957099009534},
                              {0.34155747513988366, 0.6283895611722876, 0.4665032441825573},
                              {0.20287555095036539, 0.031493873461515616, 0.5963962768163498},
                              {0.16578779761039084, 0.9912861916012706, 0.42802678334893873},
                              {0.2471370497486361, 0.44502514760976464, 0.5232473472428995},
                              {0.3863618791121754, 0.8047726828173534, 0.247533951995163},
                              {0.26316855790419325, 0.9450763332096711, 0.9315753253855549},
                              {0.5102393313852727, 0.39350674526168633, 0.695417177201566},
                              {0.0872352780964117, 0.5916990657513792, 0.36318233801408367},
                              {0.5906162802790682, 0.5235251532718318, 0.0793124965015429},
                              {0.7841381013196744, 0.24821321152577352, 0.7376926241555062},
                              {0.10161120121685313, 0.4184769771166499, 0.20452399121980344},
                              {0.07656658451511576, 0.8337227251117968, 0.7217913644695005},
                              {0.38189806974664253, 0.5423879979718219, 0.7729874319238951},
                              {0.54139036343125, 0.9332202422253086, 0.16992358224002085},
                              {0.7362661503764204, 0.05592606217990804, 0.19215150190973737},
                              {0.1762909860405183, 0.7683710975484471, 0.8456756395745687},
                              {0.7563287931936072, 0.4159335384657267, 0.26896470025153957},
                              {0.4141134280444469, 0.6934898843797836, 0.546790083743683},
                              {0.6337880491031562, 0.29908088954444884, 0.9826331368488552},
                              {0.6999468871563648, 0.45155266633558994, 0.615709080353753},
                              {0.679916304472225, 0.16241785374350393, 0.4035905857095},
                              {0.8912753201990756, 0.981372906618692, 0.2974989622782444},
                              {0.45093482055954853, 0.9519258387718618, 0.6226536356749679},
                              {0.4302016487772233, 0.21184536793130135, 0.8704072676254552},
                              {0.9884373526299629, 0.4845963850582196, 0.902746946588462},
                              {0.2887070316866961, 0.2172539698520774, 0.22346563314869392},
                              {0.6299682092078425, 0.8990094189094016, 0.12215159474940289},
                              {0.8525127279397594, 0.7968791238379983, 0.7895587377345886},
                              {0.5316764813677893, 0.6788709472873568, 0.6772326823789644},
                              {0.7673245206513241, 0.8670919693780266, 0.9442339889071378},
                              {0.9331194817744936, 0.7399983245672391, 0.508034205296331},
                              {0.9446975566564105, 0.1917803722236478, 0.0571861975385147}};

arma::vec ishigami(const arma::mat& U) {
  const arma::mat X = -arma::datum::pi + 2 * arma::datum::pi * U;
  return arma::sin(X.col(0)) + 7.0 * arma::square(arma::sin(X.col(1)))
         + 0.1 * arma::pow(X.col(2), 4) % arma::sin(X.col(0));
}

// Moves of +/- 10 % of one range that improve the LMP by more than the
// tolerance of the gallery check (1e-4 |LMP| + 0.01)
std::string improving_moves(Kriging& k) {
  const arma::vec theta = k.theta();
  const double best = std::get<0>(k.logMargPostFun(theta, false, false));
  std::string moves;
  for (arma::uword j = 0; j < theta.n_elem; ++j)
    for (double fac : {0.9, 1.1}) {
      arma::vec t = theta;
      t.at(j) *= fac;
      if (std::get<0>(k.logMargPostFun(t, false, false)) > best + 1e-4 * std::abs(best) + 1e-2)
        moves += "theta" + std::to_string(j + 1) + "*" + std::to_string(fac) + " ";
    }
  return moves;
}

}  // namespace

TEST_CASE("LMP fit: a premature stop on the relative reduction is resumed", "[premature]") {
  RestoreMaxRestart restore;
  const arma::vec y = ishigami(X_ishigami);
  Kriging::Parameters start;
  start.theta = arma::mat{{1.7102, 0.7171, 0.1489}};  // start 4 of the default BFGS4 fit of 2.0.0-rc3

  // max_restart = 0: no restart and no resume, the run as it stops (depends on
  // the rounding: informative only)
  Optim::set_max_restart(0);
  Kriging k0("matern5_2");
  k0.fit(y, X_ishigami, Trend::RegressionModel::Constant, false, "BFGS", "LMP", start);
  INFO("without resume: theta " << k0.theta().t() << "LMP " << k0.logMargPost()
                                << ", improving moves: " << improving_moves(k0));

  Optim::set_max_restart(10);  // default
  Kriging k("matern5_2");
  k.fit(y, X_ishigami, Trend::RegressionModel::Constant, false, "BFGS", "LMP", start);
  const arma::vec grad = std::get<1>(k.logMargPostFun(k.theta(), true, false));
  INFO("with resume: theta " << k.theta().t() << "LMP " << k.logMargPost() << ", gradient " << grad.t());
  CHECK(improving_moves(k).empty());
  CHECK(k.logMargPost() > -194.0);
  CHECK(arma::norm(grad % k.theta(), "inf") < 0.1);  // gradient in log(theta)
}

TEST_CASE("LMP fit: the default fit on ishigami is not improved by +/-10 % moves", "[premature]") {
  const arma::vec y = ishigami(X_ishigami);
  Kriging k(y, X_ishigami, "matern5_2", Trend::RegressionModel::Constant, false, "BFGS4", "LMP");
  INFO("theta " << k.theta().t() << "LMP " << k.logMargPost());
  CHECK(improving_moves(k).empty());
  CHECK(k.logMargPost() > -194.0);
}
