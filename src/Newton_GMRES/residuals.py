import jax
import jax.numpy as jnp

@jax.jit
def get_velocities(psi):

  qx=1+((jnp.roll(psi,-1,axis=0)- jnp.roll(psi,1,axis=0))/(2*dy))

  qy=jnp.zeros_like(psi)
  qy=qy.at[:,1:-1].set(-((psi[:,2:] - psi[:,:-2])/(2*dx)))

  return qx,qy

@jax.jit
def F_C(phi,psi,C,H,W,lamb,dx,dy):
  C_mid=C[:,1:-1]

  C_left=C[:,:-2]
  C_right=C[:,2:]

  C_up=jnp.roll(C,-1,axis=0)[:,1:-1]
  C_down=jnp.roll(C,1,axis=0)[:,1:-1]

  phi_mid=phi[:,1:-1]


  phi_left=phi[:,:-2]
  phi_right=phi[:,2:]

  phi_up=jnp.roll(phi,-1,axis=0)[:,1:-1]
  phi_down=jnp.roll(phi,1,axis=0)[:,1:-1]

  phi_half_x_pos=(phi_mid+phi_right)/2
  phi_half_x_neg=(phi_mid+phi_left)/2


  phi_half_y_pos=(phi_mid+phi_up)/2
  phi_half_y_neg=(phi_mid+phi_down)/2


  qx,qy=get_velocities(psi)

  qx_mid=qx[:,1:-1]
  qx_left=qx[:,:-2]
  qx_right=qx[:,2:]

  qx_half_pos_x=(qx_mid+qx_right)/2
  qx_half_neg_x=(qx_mid+qx_left)/2

  qy_mid=qy[:,1:-1]
  qy_up=jnp.roll(qy,-1,axis=0)[:,1:-1]
  qy_down=jnp.roll(qy,1,axis=0)[:,1:-1]

  qy_half_pos_y=(qy_mid+qy_up)/2
  qy_half_neg_y=(qy_mid+qy_down)/2

  diffusion_x=phi_half_x_pos*((C_right-C_mid)/(dx**2)) - phi_half_x_neg*((C_mid-C_left)/(dx**2))
  diffusion_y=phi_half_y_pos*((C_up-C_mid)/(dy**2)) - phi_half_y_neg*((C_mid-C_down)/(dy**2))

  diffusion=H*(diffusion_x + diffusion_y)

  ax_pos=qx_half_pos_x - W*phi_half_x_pos      
  ax_neg=qx_half_neg_x - W*phi_half_x_neg      

  flux_x_pos=jnp.where(ax_pos>0, ax_pos*C_mid,  ax_pos*C_right)
  flux_x_neg=jnp.where(ax_neg>0, ax_neg*C_left, ax_neg*C_mid)

  flux_y_pos=jnp.where(qy_half_pos_y>0, qy_half_pos_y*C_mid,  qy_half_pos_y*C_up)
  flux_y_neg=jnp.where(qy_half_neg_y>0, qy_half_neg_y*C_down, qy_half_neg_y*C_mid)

  advection=(flux_x_pos - flux_x_neg)/dx + (flux_y_pos - flux_y_neg)/dy

  reaction=C_mid*(1-phi[:,1:-1])

  C_deriv_y = (C_up - C_down)/(2*dy)

  phiC=jnp.zeros_like(C)
  phiC=phiC.at[:,1:-1].set(diffusion-advection-reaction +lamb*C_deriv_y )

  phi_C=phiC.at[:,-1].set(C[:,-1] -0)
  phi_C=phi_C.at[:,0].set(C[:,0] -1)

  return phi_C

@jax.jit
def F_phi(C, phi, S, W, lamb, dx, phi0):
  phi_x = jnp.zeros_like(phi)
  phi_x = phi_x.at[:, :-2].set(
      (-3.0*phi[:, :-2] + 4.0*phi[:, 1:-1] - phi[:, 2:]) / (2.0*dx))
  phi_x = phi_x.at[:, -2].set((phi[:, -1] - phi[:, -2]) / dx)

  phi_y = (jnp.roll(phi, -1, axis=0) - jnp.roll(phi, 1, axis=0)) / (2*dy)  

  R = S*C*(1.0 - phi) + W*phi_x + lamb*phi_y
  R = R.at[:, -1].set(phi[:, -1] - phi0)   
  return R