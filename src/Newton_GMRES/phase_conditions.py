import jax
import jax.numpy as jnp

@jax.jit
def C_phase(C,C_ref,phi,phi_ref,dx,dy):
  C_mid=C_ref[:,1:-1]

  C_left=C_ref[:,:-2]
  C_right=C_ref[:,2:]

  phi_mid=phi_ref[:,1:-1]


  phi_left=phi_ref[:,:-2]
  phi_right=phi_ref[:,2:]

  C_phase=((C_right-C_left)/(2*dx))*(C[:,1:-1]-C_ref[:,1:-1])

  phi_phase=((phi_right-phi_left)/(2*dx))*(phi[:,1:-1]-phi_ref[:,1:-1])

  phase_con=jnp.sum(jnp.trapezoid(phi_phase+C_phase,axis=1,dx=dx),axis=0)

  normalized_C = ((C_right-C_left)/(2*dx))**2
  normalized_phi = ((phi_right-phi_left)/(2*dx))**2
  norm_sum= jnp.sum(jnp.trapezoid(normalized_C+normalized_phi,axis=1,dx=dx),axis=0)

  return phase_con/norm_sum


@jax.jit
def g_y(C, C_ref, phi, phi_ref, dx, dy):
  C_ref_up    = jnp.roll(C_ref,   -1, axis=0)[:, 1:-1]
  C_ref_down  = jnp.roll(C_ref,    1, axis=0)[:, 1:-1]
  phi_ref_up   = jnp.roll(phi_ref, -1, axis=0)[:, 1:-1]
  phi_ref_down = jnp.roll(phi_ref,  1, axis=0)[:, 1:-1]

  dCy_ref   = (C_ref_up   - C_ref_down)   / (2*dy)
  dphiy_ref = (phi_ref_up - phi_ref_down) / (2*dy)

  C_phase_y   = dCy_ref   * (C[:, 1:-1]   - C_ref[:, 1:-1])
  phi_phase_y = dphiy_ref * (phi[:, 1:-1] - phi_ref[:, 1:-1])

  phase_con = jnp.sum(jnp.trapezoid(C_phase_y + phi_phase_y, axis=1, dx=dx), axis=0)

  norm_sum = jnp.sum(jnp.trapezoid(dCy_ref**2 + dphiy_ref**2, axis=1, dx=dx), axis=0)

  return phase_con / norm_sum