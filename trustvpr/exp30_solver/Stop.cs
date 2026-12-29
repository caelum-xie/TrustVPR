using System.Runtime.InteropServices;

// The state stores only previous proposal scores. Zero includes empty windows.
class History {
    readonly double[] values=new double[402];
    int count=2, mass=12;
    public History(){values[0]=.15; values[1]=.05;}
    public void Observe(double x){
        mass++;
        if(x<=0)return;
        int j=count++;
        while(j>0 && values[j-1]<x){values[j]=values[j-1];j--;}
        values[j]=x;
    }
    // Expected q-th largest score of m future iid draws, ignoring release dates.
    public double Price(int m,int q){
        if(m<q)return 0;
        double price=0;
        for(int i=0;i<count;i++){
            double p=(i+1.0)/mass, odds=p/(1-p);
            double cdf=Math.Pow(1-p,m);
            cdf*=1+(q>=2?m*odds:0)+(q>=3?m*(m-1)*.5*odds*odds:0);
            price+=(values[i]-values[i+1])*Math.Clamp(1-cdf,0,1);
        }
        return price;
    }
    // Bellman continuation under current empirical distribution, indexed by used quota.
    public double Bellman(int start,int n,int w,int used){
        Span<double> v=stackalloc double[4];
        v.Clear();
        int cap=n/100;
        for(int lo=(n-1)/w*w;lo>=start;lo-=w){
            int limit=(Math.Min(n,lo+w)*cap+n-1)/n;
            for(int k=used;k<limit;k++){
                double cost=v[k]-v[k+1],extra=0;
                for(int i=0;i<count && values[i]>cost;i++)extra+=values[i]-cost;
                v[k]+=extra/mass;
            }
        }
        return v[used]-v[used+1];
    }
}

class Stop {
    static T[] Read<T>(Stream s,int size) where T:unmanaged {
        T[] a=new T[size]; s.ReadExactly(MemoryMarshal.AsBytes(a.AsSpan()));return a;
    }
    static void Main(string[] args){
        using var input=File.OpenRead(args[0]);
        using var output=new BinaryWriter(File.Create(args[1]));
        using var log=new StreamWriter(args[2]);
        System.Globalization.CultureInfo.CurrentCulture=System.Globalization.CultureInfo.InvariantCulture;
        var hdr=Read<int>(input,4);
        int n=hdr[0],rows=hdr[1],budget=hdr[2],w=hdr[3],cap=n/100;
        if(cap<1||cap>3||w>16)throw new Exception();
        var early=Read<int>(input,n);var full=Read<int>(input,n);
        var add=Read<double>(input,n);var drop=Read<double>(input,n);
        var table=Read<double>(input,n*n*4);
        var index=Read<int>(input,rows*n);var calls=Read<byte>(input,rows*n);
        var a=new int[16];var d=new int[16];
        var top=new Edge[2];var scores=new double[2];var one=new Edge[1];
        for(int t=0;t<rows;t++){
            var history=new History[]{new(),new()};
            var bounds=new Frontier[]{new(),new()};
            var positive=new Frontier[]{new(),new()}; var stats=new int[8,11];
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
                Array.Fill(scores,double.NegativeInfinity);
                for(int i=0;i<Math.Min(6,na);i++)
                for(int j=0;j<Math.Min(6,nd);j++){
                    int l=index[off+a[i]],r=index[off+d[j]],p=(l*n+r)*4;
                    if(!double.IsFinite(table[p]+table[p+1]+table[p+2])) throw new Exception("missing pair");
                    if(table[p+2]<0)continue;
                    for(int h=0;h<2;h++){
                        if(table[p+h]<=scores[h])continue;
                        scores[h]=table[p+h];
                        int gain=(full[l]==0?1:0)-(early[l]==0?1:0)-(full[r]==0?1:0)+(early[r]==0?1:0);
                        top[h]=new(a[i],d[j],0,gain,early[l]-full[l]-early[r]+full[r],false,0,0,0,0);
                    }
                }
                for(int h=0;h<2;h++){
                    double x=scores[h];
                    var hist=history[h];
                    if(double.IsFinite(x)){
                        one[0]=top[h];
                        bounds[h].Merge(one,1,limit); if(x>0)positive[h].Merge(one,1,limit);
                        for(int j=0;j<4;j++){
                            int k=4*h+j,used=stats[k,0],q=cap-used;
                            stats[k,4]++;
                            if(x>0)stats[k,5]++;
                            double cut=used>=limit ? double.PositiveInfinity : j switch{
                                0=>0,
                                1=>.1*(n-hi)/n/q,
                                2=>hist.Price((n-hi+w-1)/w,q),
                                _=>hist.Bellman(hi,n,w,used)
                            };
                            bool take=x>cut;
                            if(take){
                                stats[k,0]++;
                                stats[k,1]+=top[h].Hit;
                                stats[k,2]+=top[h].Save;
                                if(top[h].Hit>0)stats[k,3]++;
                                if(stats[k,0]==cap)stats[k,6]=hi;
                            }else if(x>0)stats[k,used>=limit?7:8]++;
                            if(t==0)log.WriteLine($"{k},{lo},{hi},{limit},{used},{top[h].Add},{top[h].Drop},{x},{cut},{(take?1:0)},{top[h].Hit},{top[h].Save}");
                        }
                    }
                    hist.Observe(x);
                }
            }
            for(int k=0;k<8;k++){
                stats[k,9]=bounds[k/4].Best(cap);
                stats[k,10]=positive[k/4].Best(cap); for(int j=0;j<11;j++)output.Write(stats[k,j]);
            }
        }
    }
}
