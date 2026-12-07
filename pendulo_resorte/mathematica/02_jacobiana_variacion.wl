(* Las mismas ecuaciones del póster, con v = dr/dt y w = dtheta/dt. *)
Clear[r, theta, v, w, g, kappa, r0, mu, gammaR, gammaTheta,
      ar, ath, estado, campo, jac, i, j, deltaR, deltaTheta,
      deltaV, deltaW, perturbacion, variacion, estadoExtendido, campoExtendido];

ar = (r w^2 + g Cos[theta] - kappa (r - r0))/(1 + mu) - gammaR v;
ath = -(2 v w + g Sin[theta])/r - gammaTheta w;
estado = {r, theta, v, w};
campo = {v, w, ar, ath};

(* En la columna j se deriva respecto de la variable j del estado. *)
jac = Table[D[campo[[i]], estado[[j]]], {i, 4}, {j, 4}];
Print["J = ", MatrixForm[jac]];

(* Perturbación infinitesimal: d(deltaX)/dt = J(X) . deltaX. *)
perturbacion = {deltaR, deltaTheta, deltaV, deltaW};
variacion = Simplify[jac . perturbacion, r > 0 && mu > 0];
Print["Derivadas de {deltaR, deltaTheta, deltaV, deltaW} = ", variacion];

(* Las primeras cuatro componentes son la trayectoria; las otras cuatro
   son la perturbación sobre esa misma trayectoria. *)
estadoExtendido = Join[estado, perturbacion];
campoExtendido = Join[campo, variacion];
Print["Y = ", estadoExtendido];
Print["dY/dt = ", campoExtendido];
Print["dY/dt para la sección de Poincaré = ",
      campoExtendido /. {gammaR -> 0, gammaTheta -> 0}];
