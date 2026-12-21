#version 330
in vec4 base;
in vec4 a;
in vec4 tone;
uniform float clock;
out vec2 st; flat out vec4 data;flat out vec4 tint;
void main(){
 vec2 uv=vec2(gl_VertexID&1,gl_VertexID>>1);
 float l=length(base.zw);
 vec2 axis=l>.0001?base.zw/l:vec2(1.,0.);
 float margin=25.*a.x;
 st=vec2(mix(-margin,l+margin,uv.x),mix(-margin,margin,uv.y));
 vec2 p=(base.xy+mat2(axis,vec2(-axis.y,axis.x))*st)/vec2(1920.,1080.);
 gl_Position=vec4(p.x*2.-1.,1.-2.*p.y,0.,1.);
 data=vec4(l/a.x,a.x,a.y,a.z+clock*1.47);
 tint=tone;
}
