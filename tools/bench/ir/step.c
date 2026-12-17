// step <binary> [args..] : count instructions between mark_begin and mark_end (non-PIE), dump rip histogram to $STEPOUT
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ptrace.h>
#include <sys/user.h>
#include <sys/wait.h>
#include <sys/personality.h>
#include <unistd.h>
#define H (1u<<20)
static unsigned long long key[H],cnt[H];
static void add(unsigned long long r){unsigned h=(r*0x9E3779B97F4A7C15ULL)>>44;while(cnt[h]&&key[h]!=r)h=(h+1)&(H-1);key[h]=r;cnt[h]++;}
static unsigned long long sym(const char*b,const char*s){char c[600],l[300];snprintf(c,600,"nm %s",b);FILE*f=popen(c,"r");unsigned long long a=0,x;char t,n[256];while(fgets(l,300,f))if(sscanf(l,"%llx %c %255s",&x,&t,n)==3&&!strcmp(n,s))a=x;pclose(f);return a;}
int main(int c,char**v){
 unsigned long long B=sym(v[1],"mark_begin"),E=sym(v[1],"mark_end"); if(!B||!E){fprintf(stderr,"no marks\n");return 2;}
 pid_t p=fork(); if(!p){personality(ADDR_NO_RANDOMIZE);ptrace(PTRACE_TRACEME,0,0,0);execv(v[1],v+1);_exit(9);}
 int st;waitpid(p,&st,0); long o=ptrace(PTRACE_PEEKTEXT,p,B,0); ptrace(PTRACE_POKETEXT,p,B,(o&~0xffL)|0xcc);
 ptrace(PTRACE_CONT,p,0,0);waitpid(p,&st,0); if(!WIFSTOPPED(st)){fprintf(stderr,"exited early\n");return 3;}
 struct user_regs_struct r;ptrace(PTRACE_GETREGS,p,0,&r);ptrace(PTRACE_POKETEXT,p,B,o);r.rip=B;ptrace(PTRACE_SETREGS,p,0,&r);
 unsigned long long n=0,last=0;for(;;){if(r.rip==E)break;if(r.rip!=last){add(r.rip);n++;}last=r.rip;ptrace(PTRACE_SINGLESTEP,p,0,0);waitpid(p,&st,0);if(!WIFSTOPPED(st)){fprintf(stderr,"died\n");return 4;}ptrace(PTRACE_GETREGS,p,0,&r);}
 ptrace(PTRACE_DETACH,p,0,0);waitpid(p,&st,0);
 char*out=getenv("STEPOUT");if(out){FILE*f=fopen(out,"w");for(unsigned i=0;i<H;i++)if(cnt[i])fprintf(f,"%llx %llu\n",key[i],cnt[i]);fclose(f);}
 printf("%llu\n",n);return 0;}
