(* Energías por unidad de masa. v = dr/dt y w = dtheta/dt. *)
Clear[r, theta, v, w, ar, ath, mu, kappa, g, r0, gammaR, gammaTheta,
      cinetica, potencial, lag, derivadaT, el, fuerzas, incognitas,
      sinDisipacion, conDisipacion, t0, radio, u, z, escalas, adimensional];

cinetica = (1 + mu) v^2/2 + r^2 w^2/2;
potencial = kappa (r - r0)^2/2 - g r Cos[theta];
lag = cinetica - potencial;

(* Derivada total con ar = dv/dt y ath = dw/dt. *)
derivadaT[f_] := v D[f, r] + w D[f, theta] + ar D[f, v] + ath D[f, w];
el = {derivadaT[D[lag, v]] - D[lag, r],
      derivadaT[D[lag, w]] - D[lag, theta]};
incognitas = {ar, ath};

(* Primero se resuelven las dos ecuaciones sin disipación. *)
sinDisipacion = Simplify[
    incognitas /. First[Solve[Thread[el == {0, 0}], incognitas]],
    r > 0 && mu > 0];
Print["Sin disipación, {r'', theta''} = ", sinDisipacion];

(* Las fuerzas generalizadas están divididas por m.
   Al despejar, dan -gammaR v y -gammaTheta w en las aceleraciones. *)
fuerzas = {-(1 + mu) gammaR v, -r^2 gammaTheta w};
conDisipacion = Simplify[
    incognitas /. First[Solve[Thread[el == fuerzas], incognitas]],
    r > 0 && mu > 0];
Print["Con disipación, {r'', theta''} = ", conDisipacion];

(* Escalas: r = r0 R, t = t0 tau, t0^2 = r0/g.
   En el código, radio = R, u = dR/dtau y z = dtheta/dtau. *)
escalas = {r -> r0 radio, v -> r0 u/t0, w -> z/t0, g -> r0/t0^2};
adimensional = Simplify[
    {t0^2/r0, t0^2} (conDisipacion /. escalas),
    radio > 0 && r0 > 0 && t0 > 0 && mu > 0];
Print["Respecto de tau, {R'', theta''} = ", adimensional];
Print["Caso conservativo adimensional = ",
      adimensional /. {gammaR -> 0, gammaTheta -> 0}];
