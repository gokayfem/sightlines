#version 330
uniform sampler2D rawFilm,density;
uniform vec4 eye;
uniform vec4 stage;
uniform vec3 focus;
uniform float tm,activation;
in vec2 P;
out vec4 color;
const vec2 size=vec2(1920.,1080.);
const vec3 copper=vec3(1.,.355,.095);
const vec3 frost=vec3(.814,.907,.98);
const vec3 teal=vec3(.025,1.,.895);
float sat(float a){return clamp(a,0.,1.);}
float g(float a){return exp(-a*a);}
float sq(float a){return a*a;}
float ribbon(float x,float w){return 1.-smoothstep(0.,1.,abs(x)-w+.46);}
vec3 grade(vec2 uv,float s){
 vec3 p=texture(rawFilm,uv).bgr;
 float y=dot(p,vec3(.385,.415,.20));

 float l=1.-exp(-pow(y*1.54,1.26)*1.36);
 vec3 sh=vec3(.016,.037,.058)+l*vec3(.79,.96,1.02);
 vec3 hi=mix(sh,vec3(.98,.96,.884)*l,smoothstep(.24,.68,l));
 vec3 v=mix(hi,vec3(l),.19)+.071*(p-y);
 v=mix(p,v,s);
 return v;
}
void main(){
 vec2 uv=P/size;
 vec2 v=stage.xy+(P-size*.5)/stage.z;
 vec2 uv0=clamp(v/size,vec2(.00003),vec2(.99997));
 vec3 c=grade(uv0,activation);
 float rad=length((uv-.5)*vec2(1.,.92));
 c*=1.-.52*rad*rad;
 float veil=smoothstep(627.,974.,P.y);
 c=mix(c,vec3(.005,.022,.033),activation*veil*.95);
 c*=1.-.21*activation*smoothstep(535.,790.,P.y);
 if(eye.w>.01 && P.x>1463.&&P.y>793.&&P.y<963.&&P.x<1854.){
    vec2 local=P-vec2(1658.,878.);
    vec2 ext=abs(local)-vec2(183.,73.);
    float d=max(ext.x,ext.y);
    vec3 closeup=grade((eye.xy+local*eye.z)/size,1.);
    vec3 sharp=closeup*1.62;
    sharp-=.155*(grade((eye.xy+(local+vec2(3.,0.))*eye.z)/size,1.)+grade((eye.xy+(local-vec2(3.,0.))*eye.z)/size,1.)+grade((eye.xy+(local+vec2(0.,3.))*eye.z)/size,1.)+grade((eye.xy+(local-vec2(0.,3.))*eye.z)/size,1.));
    float u=sat(-.02*d);
    vec3 lens=sharp*(1.-.20*sq(length(local/vec2(204.,108.))))*1.19;
    lens+=focus*.039*g(local.y/48.);
    lens*=.953+.047*sin(P.y*2.05);
    lens=mix(lens,vec3(.021,.067,.078),.33*(1.-u));
    c=mix(c,lens,eye.w*(1.-smoothstep(-1.,0.,d)));
    float corner=step(-17.,min(ext.x,ext.y));
    c=mix(c,mix(frost,focus,corner),ribbon(d,.55+corner*.62)*eye.w*(.39+.61*corner));
    c+=focus*.18*eye.w*ribbon(local.y,.42)*step(38.,abs(local.x))*step(d,0.);
 }
 // Smoothed angular-density field, driven by the estimates for the current frame.
 vec2 t=P-vec2(496.,933.);
 if(t.x>=0.&&t.x<=838.&&t.y>=-171.&&t.y<27.){
    float x=clamp(t.x/838.,0.,1.);
    float ang=(x-.5)*140.;
    float edge=smoothstep(0.,.05,min(x,1.-x));
    vec3 ink=mix(mix(copper,frost,smoothstep(-16.,-6.,ang)),teal,smoothstep(6.,16.,ang));
    float ht=texture(density,vec2(x,.5)).r*132.;
    float hm=texture(density,vec2(x,.5)).g*132.;
    float bar=g((fract(t.x*.158)-.5)*3.42);
    float a=t.y+ht;
    float line=g(a*.64);
    float bloom=.33*g(a*.16)+.164*g(a*.051);
    float hist=smoothstep(-1.,.5,a)*smoothstep(-.7,.76,-t.y)*(.24+.76*bar);
    vec3 cc=ink*edge*(.52*hist*(1.-.8*sat(a/max(1.,ht)))+bloom+line*.85);
    cc+=.52*edge*line;
    cc+=ink*.14*g((t.y+hm)*.83)*edge;
    float delta=abs(fract(ang/10.+.5)-.5);
    float minor=abs(fract(ang/2.+.5)-.5);
    float tick=ribbon(12.*minor,.46)*step(0.,t.y)*step(t.y,5.);
    tick+=ribbon(60.*delta,.56)*step(0.,t.y)*step(t.y,11.);
    cc+=frost*.4*(tick+ribbon(t.y,.41));
    cc+=frost*.136*ribbon(delta*60.,.51)*step(t.y,0.)*step(-125.,t.y)*(1.-smoothstep(.1,.36,abs(fract(t.y*.165)-.5)));
    cc+=ink*.57*ribbon(t.x-419.,.47)*step(t.y,11.)*step(-146.,t.y);
    c+=cc*stage.w;
 }
 color=vec4(c,1.);
}
