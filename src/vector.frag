#version 330
in vec2 st;flat in vec4 data;flat in vec4 tint;out vec4 color;
// INSERT SDF
float bell(float t){return exp(-t*t);}
float full(float d,float a){return 1.-smoothstep(-a,a,d);}
void main(){
 vec2 p=st/data.y;
 float L=data.x;
 float aa=max(.32,.61*fwidth(p.y));
 float lead=data.z;
 float r=3.93+lead*.94;
 float theta=atan(p.y,p.x);
 float eye=abs(sdCircle(p,r));
 float ring=full(eye-.75,aa);
 float dot0=full(length(p)-1.41,aa);
 float reticle=full(abs(sdCircle(p,r+3.))-.49,aa)*smoothstep(.62,.85,cos(theta*4.+data.w*.53));
 float strength=smoothstep(6.,19.,L);
 float k=mix(.46,1.,smoothstep(11.,39.,L));
 vec2 tip=vec2(L,0.);
 vec2 rel=(p-tip)/k;
 float tri=sdTriangle(rel,vec2(.26,0.),vec2(-14.4,6.4),vec2(-14.4,-6.4));
 float notch=sdTriangle(rel,vec2(-9.51,0.),vec2(-17.,8.),vec2(-17.,-8.));
 float head=max(tri,-notch)*k;
 float fin=full(head-.19,aa)*strength;
 float line=sdSegment(p,vec2(r+2.,0.),vec2(max(r+2.3,L-7.*k),0.));
 float trail=clamp((p.x-r)/max(1.,L-r),0.,1.);
 float beam=full(line-mix(.64,1.48,trail),aa)*strength;
 float flare=bell((trail-fract(data.w)) * 8.)*sin(3.141593*trail);
 float slit=sdSegment(vec2(rel.x,abs(rel.y)),vec2(-15.7,1.14),vec2(-19.6,5.48))*k;
 float speed=full(slit-.77,aa)*smoothstep(34.,49.,L);
 float core=max(max(fin,beam),max(ring,dot0));
 float shadow=max(max(full(head-2.04,aa),full(line-3.35,aa))*strength,full(length(p)-5.3,aa));
 vec3 base=tint.rgb;
 float halo=bell(eye*.244)*.28+strength*(bell(line*.22)*(.27+.45*flare)+bell(head*.182)*.54+bell(line*.082)*.12);
 float hot=dot0+.31*ring+fin*.28+beam*(.19+.8*flare);
 vec3 c=base*(core+halo+.83*speed+.64*reticle)+hot*.76;
 float alpha=clamp(.61*shadow+.52*core+halo*.39+.34*reticle+.76*speed,0.,1.);
 color=vec4(c,alpha)*tint.a;
}
