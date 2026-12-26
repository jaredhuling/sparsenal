#ifndef SPARSENAL_PATH_STOP_H
#define SPARSENAL_PATH_STOP_H

// Early termination of a lambda path. Semantics deliberately match glmnet's
// dfmax / pmax / fdev / devmax so that behavior is familiar and conservative:
// dfmax and pmax are evaluated on the solve just completed and prevent the
// NEXT one; the deviance rules fire on the current solve's dev.ratio.
//
// Measured 2026-07-25: the tail of a saturated path is both the most expensive
// region (active-set factorization is superlinear in the nonzero count) and the
// least useful (it fits 170-497 variables to explain 10).
struct PathStop {
  int    dfmax   = -1;      // -1 => inactive
  int    pmax    = -1;      // -1 => inactive
  double fdev    = 1e-5;    // <= 0 => inactive
  double devmax  = 0.999;   // >= 1 => inactive
  double nulldev = 0.0;     // <= 0 => deviance rules inactive
  double dr_prev = 0.0;     // running dev.ratio, updated by should_stop
  int    mnlam   = 5;       // minimum number of lambdas solved before ANY rule
                             // may fire, mirroring glmnet.control()$mnlam.
  int    nsolved = 0;       // running count of should_stop() calls (= lambdas
                             // solved so far); incremented on every call.

  // Faces of a generalized-lasso path, for the fdev hold. A face is the
  // structure of a fit: which coefficients are active and which rows of D are
  // not fused, with their signs, read from the duals at their bounds
  // (genlasso_face_signature in ssnal_engine_genlasso.h); within one face the
  // Gaussian path is affine in lambda. With a small lasso weight gamma (or a
  // D that stacks a small multiple of the identity under a fusion operator)
  // lambda_max grows like 1/gamma, and over the long stretch from there down
  // to the lambda at which the fusion structure forms, the fit stays in the
  // first face after the head: a constant vector, shrinking toward zero. Its
  // deviance gain per step decays geometrically, so fdev read that stretch as
  // a saturated path (37 of 100 lambdas, stopping at 1e5 where the structure
  // forms below 2e3). first_face() is true while the fit is in the
  // head's face or the one face after it, so the hold ends at the second
  // change of face. Only certified points (trusted) advance the state: the
  // duals of an uncertified point can read a face the path never had. On the
  // standing fused, trend, graph and GLM designs (November 2026) the hold
  // changed no stopping point. The face state is carried with the PathStop
  // from the predictor into the engine.
  int faces_seen = 0;
  unsigned long long face_head = 0, face_next = 0;
  bool first_face(unsigned long long sig, bool trusted = true) {
    if (!trusted) return faces_seen < 3;
    if (faces_seen == 0) { face_head = sig; faces_seen = 1; return true; }
    if (faces_seen >= 3) return false;
    if (sig == face_head || (faces_seen == 2 && sig == face_next)) return true;
    if (faces_seen == 1) { face_next = sig; faces_seen = 2; return true; }
    faces_seen = 3; return false;
  }

  // True iff some rule that depends on `dev` can possibly fire, i.e. it is
  // worth the caller paying for a deviance computation at all. Both the
  // devmax test (needs dr) and the fdev test (needs dr - dr_prev) require
  // `dev`; if neither is active there is no reason to compute it.
  bool needs_deviance() const {
    return nulldev > 0.0 && (devmax < 1.0 || fdev > 0.0);
  }

  // `trusted` = false marks a point the solver left uncertified: its deviance
  // can be far off (generalized-lasso trend filters at large lambda), so it
  // neither fires a deviance rule nor becomes the fdev baseline.
  // `fdev_hold` = true keeps the fdev rule from firing at this point (it still
  // becomes the baseline). The generalized lasso sets it while the path is in
  // its first face (first_face below), so a small deviance gain there does not
  // end the path.
  bool should_stop(int df, int n_ever_active, double dev, bool trusted = true,
                   bool fdev_hold = false) {
    ++nsolved;
    const bool have_dr = nulldev > 0.0 && trusted;
    const double dr = have_dr ? 1.0 - dev / nulldev : 0.0;
    // glmnet gates its whole truncation block on having solved at least
    // mnlam lambdas; below that floor no rule may fire, but dr_prev still
    // needs to track the running dev.ratio so the fdev delta is measured
    // from the correct baseline once the floor is reached.
    if (nsolved < mnlam) {
      if (have_dr) dr_prev = dr;
      return false;
    }
    if (dfmax >= 0 && df > dfmax) return true;
    if (pmax  >= 0 && n_ever_active > pmax) return true;
    if (have_dr) {
      if (devmax < 1.0 && dr > devmax) return true;
      // Relative deviance gain; guard the first lambda, where dr_prev is 0 and
      // the test would fire spuriously on a near-null model.
      if (fdev > 0.0 && !fdev_hold && dr > 0.0 && dr - dr_prev < fdev * dr) { dr_prev = dr; return true; }
      dr_prev = dr;
    }
    return false;
  }
};

#endif  // SPARSENAL_PATH_STOP_H
