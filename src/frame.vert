#version 330
out vec2 P;
void main(){
 vec2 p=vec2(2*(gl_VertexID&1),gl_VertexID&2);
 P=p*vec2(1920.,1080.);
 gl_Position=vec4(2.*p.x-1.,1.-2.*p.y,0.,1.);
}
