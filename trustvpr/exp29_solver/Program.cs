// EXP-29. Offline bounds see the labels. Eligibility, greedy proposals and
// actual allocation depend only on scores, indices and released quota.
using System.Runtime.InteropServices;

readonly record struct Edge(int Add,int Drop,int Bits,int Hit,int Save,bool High,double Tree,double Rank,double Risk,double Prob);

sealed class Frontier {
    // For a fixed count and gain, retain only the maximum signed risk saving.
    const int Offset=6, Width=13, Missing=-999;
    readonly int[] global=new int[52], window=new int[52];
    public Frontier(){Array.Fill(global,Missing);global[Offset]=0;}
    public void Merge(Edge[] edges,int count,int limit){
        if(count==0 || limit==0) return;
        Array.Fill(window,Missing);
        for(int i=0;i<count;i++){
            ref readonly var x=ref edges[i];
            int u=Width+Offset+x.Hit;
            window[u]=Math.Max(window[u],x.Save);
            if(limit<2) continue;
            for(int j=i+1;j<count;j++){
                ref readonly var y=ref edges[j];
                if((x.Bits&y.Bits)!=0) continue;
                int v=u+Width+y.Hit, save=x.Save+y.Save;
                window[v]=Math.Max(window[v],save);
                if(limit<3) continue;
                int used=x.Bits|y.Bits;
                for(int k=j+1;k<count;k++){
                    ref readonly var z=ref edges[k];
                    if((used&z.Bits)!=0) continue;
                    int q=v+Width+z.Hit;
                    window[q]=Math.Max(window[q],save+z.Save);
                }
            }
        }
        // Descending count prevents combining a window with itself.
        for(int prev=limit-1;prev>=0;prev--){
            for(int h=-2*prev;h<=2*prev;h++){
                int ix=prev*Width+Offset+h;
                int old=global[ix];
                if(old==Missing) continue;
                for(int t=1;t<=limit-prev;t++){
                    for(int gain=-2*t;gain<=2*t;gain++){
                        int k=t*Width+gain;
                        int r=window[Offset+k];
                        if(r!=Missing) global[ix+k]=Math.Max(global[ix+k],old+r);
                    }
                }
            }
        }
    }
    public int Best(int cap){
        int best=0;
        for(int c=1;c<=cap;c++)
            for(int h=2*c;h>best;h--)
                if(global[c*Width+Offset+h]>=0){best=h;break;}
        return best;
    }
}

sealed class Trial {
    public Frontier Filter=new(), Ranked=new();
    public int Pass, GoodPass, HighPass, HarmPass, Proposals, Swaps, Hit, Save, Wins, SafeWins, HighExec;
    public int[] Add=new int[3],Drop=new int[3];
}

class Program {
    static T[] Read<T>(Stream s,int size) where T:unmanaged {
        T[] a=new T[size]; s.ReadExactly(MemoryMarshal.AsBytes(a.AsSpan()));return a;
    }
    static void Main(string[] args){
        using var input=File.OpenRead(args[0]);
        using var output=new BinaryWriter(File.Create(args[1]));
        while(input.Position<input.Length){
            var hdr=Read<int>(input,4);
            int n=hdr[0],rows=hdr[1],budget=hdr[2],w=hdr[3],cap=n/100;
            if(cap>3 || w>16) throw new Exception("Unsupported dimensions");
            var early=Read<int>(input,n);var full=Read<int>(input,n);
            var add=Read<double>(input,n);var drop=Read<double>(input,n);
            var table=Read<double>(input,n*n*4);
            var index=Read<int>(input,rows*n);var calls=Read<byte>(input,rows*n);
            var a=new int[16];var d=new int[16];
            var edges=new Edge[36];var allowed=new Edge[36];var queue=new Edge[3];var score=new double[36];
            for(int t=0;t<rows;t++){
                var cand=new Frontier();
                var trials=new Trial[10];
                for(int k=0;k<10;k++) trials[k]=new();
                int total=0,good=0,high=0,raise=0;
                int off=t*n;
                for(int lo=0;lo<n;lo+=w){
                    int hi=Math.Min(lo+w,n),limit=(cap*hi+n-1)/n,na=0,nd=0;
                    for(int j=lo;j<hi;j++){
                        int idx=index[off+j];
                        if(calls[off+j]==0){
                            int k=na++;
                            while(k>0 && add[index[off+a[k-1]]]<add[idx]){a[k]=a[k-1];k--;}
                            a[k]=j;
                        } else {
                            int k=nd++;
                            while(k>0 && drop[index[off+d[k-1]]]>drop[idx]){d[k]=d[k-1];k--;}
                            d[k]=j;
                        }
                    }
                    if(na*nd==0) continue;
                    int ne=0;
                    for(int i=0;i<Math.Min(6,na);i++)
                    for(int j=0;j<Math.Min(6,nd);j++){
                        int l=index[off+a[i]],r=index[off+d[j]],p=(l*n+r)*4;
                        if(!double.IsFinite(table[p])) throw new Exception("Missing score");
                        int h=(full[l]==0?1:0)-(early[l]==0?1:0)-(full[r]==0?1:0)+(early[r]==0?1:0);
                        int s=early[l]-full[l]-early[r]+full[r];
                        bool bad=s<=-3 || (full[l]==10&&early[l]!=10) || (early[r]==10&&full[r]!=10);
                        edges[ne++]=new(a[i],d[j],(1<<i)|(64<<j),h,s,bad,table[p],table[p+1],table[p+2],table[p+3]);
                        total++;if(h>0&&s>=0)good++;if(bad)high++;if(s<0)raise++;
                    }
                    cand.Merge(edges,ne,limit);
                    for(int k=0;k<10;k++){
                        var trial=trials[k];
                        int policy=k%5, count=0;
                        for(int j=0;j<ne;j++){
                            ref readonly var z=ref edges[j];
                            double u=k<5?z.Tree:z.Rank;
                            bool pass=policy switch {
                                1=>z.Risk>=0,
                                2=>z.Prob<=.20,
                                4=>z.Prob<=.10+.20*Math.Clamp(u,0,1)+.05*budget/100.0,
                                _=>true
                            };
                            if(!pass) continue;
                            trial.Pass++;
                            if(z.Hit>0&&z.Save>=0)trial.GoodPass++;
                            if(z.High)trial.HighPass++;
                            if(z.Save<0)trial.HarmPass++;
                            score[count]=policy==3?u-.5*z.Prob:u;
                            allowed[count++]=z;
                        }
                        if(policy!=0&&policy!=3)trial.Filter.Merge(allowed,count,limit);
                        int bits=0,nq=0;
                        while(nq<limit){
                            int pick=-1;
                            double max=0;
                            for(int j=0;j<count;j++){
                                if(score[j]>max && (allowed[j].Bits&bits)==0){max=score[j];pick=j;}
                            }
                            if(pick<0)break;
                            Edge z=allowed[pick];
                            queue[nq++]=z;
                            bits|=z.Bits;
                            if(trial.Swaps<limit){
                                trial.Add[trial.Swaps]=z.Add;
                                trial.Drop[trial.Swaps]=z.Drop;
                                trial.Swaps++;trial.Hit+=z.Hit;trial.Save+=z.Save;
                                if(z.Hit>0)trial.Wins++;
                                if(z.Hit>0&&z.Save>=0)trial.SafeWins++;
                                if(z.High)trial.HighExec++;
                            }
                        }
                        trial.Proposals+=nq;
                        trial.Ranked.Merge(queue,nq,limit);
                    }
                }
                int cg=cand.Best(cap);
                for(int k=0;k<10;k++){
                    var v=trials[k];
                    int filtered=(k%5==0||k%5==3)?cg:v.Filter.Best(cap);
                    int ranked=v.Ranked.Best(cap);
                    if(ranked>filtered||filtered>cg||v.Swaps>cap||Math.Abs(v.Hit)>2*cap||
                        (v.Save>=0&&v.Hit>ranked)) throw new Exception("Nested frontier check failed");
                    foreach(int value in new int[]{total,good,high,raise,v.Pass,v.GoodPass,v.HighPass,v.HarmPass,
                        v.Proposals,v.Swaps,v.Wins,v.SafeWins,v.HighExec,v.Hit,v.Save,cg,filtered,ranked})
                        output.Write(value);
                    for(int j=0;j<3;j++){output.Write(v.Add[j]);output.Write(v.Drop[j]);}
                }
            }
        }
    }
}
