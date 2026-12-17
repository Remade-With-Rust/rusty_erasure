use rusty_erasure::*; use std::hint::black_box as bb;
#[unsafe(no_mangle)] #[inline(never)] pub extern "C" fn mark_begin(){ unsafe{std::arch::asm!("nop")} }
#[unsafe(no_mangle)] #[inline(never)] pub extern "C" fn mark_end(){ unsafe{std::arch::asm!("nop;nop")} }
fn fnv(h:&mut u64,b:&[u8]){for &x in b{*h=(*h^x as u64).wrapping_mul(0x100000001b3);}}
macro_rules! run{($e:expr)=>{{ if let Ok(r)=std::env::var("TREPS"){let r:u64=r.parse().unwrap();for _ in 0..r/10{bb($e);}let t=std::time::Instant::now();for _ in 0..r{bb($e);}println!("{:.2}",t.elapsed().as_nanos() as f64/r as f64);return;} for _ in 0..3{bb($e);} mark_begin(); bb($e); mark_end(); }}}
fn main(){
 let a:Vec<String>=std::env::args().collect(); let n=|i:usize|a[i].parse::<usize>().unwrap();
 let op=a[1].as_str(); let (k,p,len,e)=(n(2),n(3),n(4),n(5)); let kn=a.get(6).map(|s|s.as_str()).unwrap_or("auto");
 let mut st:u64=((k as u64)<<32)|len as u64; let mut nx=||{st=st.wrapping_add(0x9E3779B97F4A7C15);let mut z=st;z=(z^(z>>30)).wrapping_mul(0xBF58476D1CE4E5B9);z=(z^(z>>27)).wrapping_mul(0x94D049BB133111EB);(z^(z>>31)) as u8};
 let data:Vec<Vec<u8>>=(0..k).map(|_|(0..len).map(|_|nx()).collect()).collect(); let d:Vec<&[u8]>=data.iter().map(|x|&x[..]).collect();
 let kern=kernels_named(kn).expect("kernels"); let m=if std::env::var("RS").is_ok(){Matrix::reed_solomon(k,p).unwrap()}else{Matrix::cauchy(k,p).unwrap()}; let c=Coder::with_kernels(m.clone(),kern).unwrap();
 let mut par=vec![vec![0u8;len];p]; {let mut r:Vec<&mut[u8]>=par.iter_mut().map(|x|&mut x[..]).collect();c.encode(&d,&mut r).unwrap();}
 let par0=par.clone(); let mut h=0xcbf29ce484222325u64;
 // losses: first e data shards, unless e>k
 let miss:Vec<usize>=(0..e).map(|i|(i*(k+p))/e.max(1)).collect();
 let sh:Vec<Option<&[u8]>>=(0..k+p).map(|i|if miss.contains(&i){None}else if i<k{Some(&data[i][..])}else{Some(&par0[i-k][..])}).collect();
 let pres:Vec<bool>=sh.iter().map(|x|x.is_some()).collect();
 let mut out=vec![vec![0u8;len];e];
 let (mut xp,mut xq)=(vec![0u8;len],vec![0u8;len]);
 match op{
  "encode"=>{let mut r:Vec<&mut[u8]>=par.iter_mut().map(|x|&mut x[..]).collect();run!(c.encode(&d,&mut r).unwrap());}
  "update"=>{let mut r:Vec<&mut[u8]>=par.iter_mut().map(|x|&mut x[..]).collect();run!(c.update(0,d[0],&mut r).unwrap());}
  "verify"=>{let r:Vec<&[u8]>=par0.iter().map(|x|&x[..]).collect();run!(assert!(c.verify(&d,&r).unwrap()));}
  "recover"=>{let mut r:Vec<&mut[u8]>=out.iter_mut().map(|x|&mut x[..]).collect();run!(c.recover(&sh,&miss,&mut r).unwrap());}
  "recover_with"=>{let pl=c.decode_plan(&pres,&miss).unwrap();let mut r:Vec<&mut[u8]>=out.iter_mut().map(|x|&mut x[..]).collect();run!(c.recover_with(&pl,&sh,&mut r).unwrap());}
  "plan"=>{run!(c.decode_plan(&pres,&miss).unwrap());}
  "new"=>{run!(Coder::with_kernels(Matrix::cauchy(k,p).unwrap(),kern).unwrap());}
  "xor"=>{run!(raid::xor_gen(&d,&mut xp).unwrap());}
  "pq"=>{run!(raid::pq_gen(&d,&mut xp,&mut xq).unwrap());}
  "xorcheck"=>{raid::xor_gen(&d,&mut xp).unwrap();let mut v=d.clone();v.push(&xp);run!(assert!(raid::xor_check(&v).unwrap()));}
  "pqcheck"=>{raid::pq_gen(&d,&mut xp,&mut xq).unwrap();run!(assert!(raid::pq_check(&d,&xp,&xq).unwrap().is_none()));}
  "compat"=>{let mut g=vec![0u8;k*p*32];isal::ec_init_tables(k,p,m.parity_bytes(),&mut g).unwrap();let big:Vec<Vec<u8>>=data.iter().map(|x|{let mut y=x.clone();y.push(7);y}).collect();let b:Vec<&[u8]>=big.iter().map(|x|&x[..]).collect();
    let mut o=vec![vec![0u8;len+1];p];{let mut r:Vec<&mut[u8]>=o.iter_mut().map(|x|&mut x[..]).collect();run!(isal::ec_encode_data(len,k,p,&g,&b,&mut r).unwrap());}for i in 0..p{assert_eq!(&o[i][..len],&par0[i][..]);assert_eq!(o[i][len],0);}}
  _=>panic!()}
 for x in par.iter().chain(&out).chain([&xp,&xq]){fnv(&mut h,x);} 
 if op.starts_with("recover"){for(i,&m) in miss.iter().enumerate(){assert!(out[i]==if m<k{data[m].clone()}else{par0[m-k].clone()});}}
 eprintln!("{h:016x} {}",c.kernels().name);
}
