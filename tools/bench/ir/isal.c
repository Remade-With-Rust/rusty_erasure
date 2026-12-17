#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "erasure_code.h"
#include "raid.h"
extern void ec_encode_data_avx2(int,int,int,unsigned char*,unsigned char**,unsigned char**);extern void ec_encode_data_sse(int,int,int,unsigned char*,unsigned char**,unsigned char**);extern void ec_encode_data_update_avx2(int,int,int,int,unsigned char*,unsigned char*,unsigned char**);
__attribute__((noinline)) void mark_begin(void){__asm__ volatile("nop");}
__attribute__((noinline)) void mark_end(void){__asm__ volatile("nop;nop");}
#include <time.h>
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec*1e9+t.tv_nsec;}
#define RUN(x) do{char*tr=getenv("TREPS");if(tr){long r=atol(tr);for(long w=0;w<r/10;w++){x;}double t0=now();for(long w=0;w<r;w++){x;}printf("%.2f\n",(now()-t0)/r);return 0;}for(int w=0;w<3;w++){x;}mark_begin();x;mark_end();}while(0)
int main(int c,char**v){const char*op=v[1];int k=atoi(v[2]),p=atoi(v[3]),len=atoi(v[4]),e=atoi(v[5]),m=k+p;
 unsigned char*a=malloc(m*k),*g=malloc(m*k*32),*b=malloc(k*k),*inv=malloc(k*k),*cf=malloc(m*k);unsigned char*d[300],*q[300],*s[300];
 gf_gen_cauchy1_matrix(a,m,k);ec_init_tables(k,p,a+k*k,g);
 for(int j=0;j<m+2;j++){posix_memalign((void**)&d[j],64,len+64);for(int i=0;i<len;i++)d[j][i]=rand();}
 for(int j=0;j<p;j++)q[j]=d[k+j];
 if(v[6]&&!strcmp(op,"encode")){ec_init_tables_base(k,p,a+k*k,g);if(v[6][0]=='a')RUN(ec_encode_data_avx2(len,k,p,g,d,q));else RUN(ec_encode_data_sse(len,k,p,g,d,q));}
 else if(v[6]&&!strcmp(op,"update")){ec_init_tables_base(k,p,a+k*k,g);RUN(ec_encode_data_update_avx2(len,k,p,0,g,d[0],q));}
 else if(v[6]&&!strcmp(op,"new"))RUN({gf_gen_cauchy1_matrix(a,m,k);ec_init_tables_base(k,p,a+k*k,g);});
 else if(!strcmp(op,"encode"))RUN(ec_encode_data(len,k,p,g,d,q));
 else if(!strcmp(op,"update"))RUN(ec_encode_data_update(len,k,p,0,g,d[0],q));
 else if(!strcmp(op,"recover_with")){ec_init_tables(k,e,a+k*k,g);RUN(ec_encode_data(len,k,e,g,d,q));}
 else if(!strcmp(op,"new"))RUN({gf_gen_cauchy1_matrix(a,m,k);ec_init_tables(k,p,a+k*k,g);});
 else if(!strcmp(op,"plan")){ // survivors + invert + init, data losses only composition
  RUN({int r=0;for(int i=0;i<m&&r<k;i++){int miss=0;for(int x=0;x<e;x++)if(i==x*m/e)miss=1;if(!miss){memcpy(b+r*k,a+i*k,k);r++;}}
   gf_invert_matrix(b,inv,k);for(int x=0;x<e;x++){int t=x*m/e;if(t<k)memcpy(cf+x*k,inv+t*k,k);else for(int i=0;i<k;i++){unsigned char z=0;for(int j=0;j<k;j++)z^=gf_mul(inv[j*k+i],a[t*k+j]);cf[x*k+i]=z;}}
   ec_init_tables(k,e,cf,g);});}
 else if(!strcmp(op,"xor")){d[k]=d[m+1];RUN(xor_gen(k+1,len,(void**)d));}
 else if(!strcmp(op,"pq")){RUN(pq_gen(k+2,len,(void**)d));}
 else if(!strcmp(op,"xorcheck")){xor_gen(k+1,len,(void**)d);RUN(xor_check(k+1,len,(void**)d));}
 else if(!strcmp(op,"pqcheck")){pq_gen(k+2,len,(void**)d);RUN(pq_check(k+2,len,(void**)d));}
 else return 1; return 0;}
