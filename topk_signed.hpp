#pragma once
// Included in app::topk, after Formula. Only binate targets use this path.
// A reduced decision node describes the residual Boolean function, not a
// family of cut sets. The conjunction for an omitted variable is requested
// only by the ranking cursor and is shared with all other residuals.
struct SignedRank {
    const Formula& f;
    Stats& stats;
    struct Node {int var,lo,hi,stream=-1;};
    struct Cache {int a=0,b=0,out=0;};
    vector<Node> nodes{{INT32_MAX,0,0},{INT32_MAX,1,1}};
    IDs table=IDs(2048);
    vector<Cache> cache=vector<Cache>(4096);
    IDs vars,order;
    size_t calls=0;
    explicit SignedRank(const Formula& f,Stats& stats):f(f),stats(stats),order(f.names.size(),-1){}
    // Group the basic events of overlapping branch conditions. Use the
    // original graph here so opposite polarities refer to the same gate.
    // This is only a layout hint. The Boolean input to compile is unchanged.
    void arrange(const Graph& g){
        int top=g.root;
        for(;;){
            int only=-1;
            for(int v:g.nodes[top].children){
                if(!g.nodes[v].k&&f.names[v].empty())continue;
                if(only>=0){only=-1;break;}
                only=v;
            }
            if(only<0)break;
            top=only;
        }
        const auto& paths=g.nodes[top].children;
        if(paths.size()<2||paths.size()>4096)return;
        struct Group {int count=0;IDs vars;};
        vector<Group> groups;
        IDs index(g.nodes.size(),-1),seen(g.nodes.size(),-1);
        size_t work=0;
        for(int p:paths)for(int child:g.nodes[p].children){
            int& id=index[child];
            if(id<0){
                if(groups.size()>=512)return;
                id=int(groups.size());
                auto& members=groups.emplace_back().vars;
                IDs todo{child};
                while(!todo.empty()){
                    if(++work>200000)return;
                    int u=todo.back();todo.pop_back();
                    if(seen[u]==id)continue;
                    seen[u]=id;
                    auto& n=g.nodes[u];
                    if(!n.k&&!f.names[u].empty())members.push_back(u);
                    todo.insert(todo.end(),n.children.rbegin(),n.children.rend());
                }
            }
            ++groups[id].count;
        }
        for(;;){
            int best=-1;
            size_t high=0,denom=1;
            for(int i=0;i<int(groups.size());++i){
                auto& a=groups[i];
                if(!a.count||a.vars.empty())continue;
                size_t used=0;
                for(int x:a.vars)used+=order[x]>=0;
                if(used==a.vars.size()){a.count=0;continue;}
                if(best<0||used*denom>high*a.vars.size()||
                   (used*denom==high*a.vars.size()&&a.count>groups[best].count)){
                    high=used;denom=a.vars.size();best=i;
                }
            }
            if(best<0)break;
            for(int x:groups[best].vars)if(order[x]<0){
                order[x]=int(vars.size());
                vars.push_back(x);
            }
            groups[best].count=0;
        }
    }
    static size_t hash(int a,int b,int c){
        size_t x=size_t(a)*0x9e3779b185ebca87ULL+size_t(b)*0xc2b2ae3d27d4eb4fULL+size_t(c)*0x165667b19e3779f9ULL;
        return x^(x>>32);
    }
    size_t slot(const Node& n)const{
        size_t pos=hash(n.var,n.lo,n.hi)&(table.size()-1);
        while(int id=table[pos]){
            const Node& v=nodes[id];
            if(v.var==n.var&&v.lo==n.lo&&v.hi==n.hi)break;
            pos=(pos+1)&(table.size()-1);
        }
        return pos;
    }
    int make(int var,int lo,int hi){
        if(lo==hi)return lo;
        Node n{var,lo,hi};
        auto pos=slot(n);
        if(table[pos])return table[pos];
        if(nodes.size()>=2000000)throw runtime_error("Top-K signed cofactor node budget reached; no unverified ranking returned");
        int id=int(nodes.size());
        table[pos]=id;
        nodes.push_back(n);
        if(nodes.size()*3>table.size()*2){
            table.assign(table.size()*2,0);
            for(int i=2;i<=id;++i)table[slot(nodes[i])]=i;
            if(cache.size()<1048576)cache.resize(cache.size()*2);
        }
        return id;
    }
    int apply(bool all,int a,int b){
        if(a==b)return a;
        if(a>b)std::swap(a,b);
        if(a==0)return all?0:b;
        if(a==1)return all?b:1;
        int key=all?a:-a;
        auto pos=hash(key,b,0)&(cache.size()-1);
        auto hit=cache[pos];
        if(hit.a==key&&hit.b==b)return hit.out;
        if(++calls>30000000)throw runtime_error("Top-K signed cofactor work budget reached; no unverified ranking returned");
        const auto x=nodes[a],y=nodes[b];
        int var=std::min(x.var,y.var);
        int lo=apply(all,x.var==var?x.lo:a,y.var==var?y.lo:b);
        int hi=apply(all,x.var==var?x.hi:a,y.var==var?y.hi:b);
        int out=make(var,lo,hi);
        cache[pos]={key,b,out};
        return out;
    }
    int compile(int root,int threads=1,size_t budget=0,bool eager=false){
        if(root<2)return root;
        auto reachable=f.reachable(root);
        for(int u:reachable){
            int x=f.nodes[u].literal;
            if(x>=0&&order[x/2]<0){
                order[x/2]=int(vars.size());
                vars.push_back(x/2);
            }
        }
        if(vars.size()>1536)throw runtime_error("Top-K signed cofactor depth budget reached");
        IDs id(f.nodes.size(),-1);
        id[0]=0;id[1]=1;
        // Even when final cuts cannot be multiplied (shared variables or
        // voting), independent construction of ROBDD fragments is safe.
        // Import into ONE unique table with the same variable order, then
        // run Apply and consensus across the boundary before ranking.
        const size_t bytes=(size_t(8)<<20)+sizeof(int)*(order.size()+f.nodes.size()*3);
        int limit=int(std::min<size_t>(threads,budget/bytes));
        if(limit>1&&(eager||reachable.size()>=256)){
            IDs frontier,stack{root};
            vector<char> seen(f.nodes.size());
            while(!stack.empty()){
                int u=stack.back();stack.pop_back();
                if(seen[u])continue;
                seen[u]=1;
                if(u!=root&&f.boundaries.count(u)){frontier.push_back(u);continue;}
                for(int c:f.nodes[u].in)stack.push_back(c);
            }
            if(frontier.size()<2){
                frontier.clear();
                for(int c:f.nodes[root].in)if(f.nodes[c].literal<0)frontier.push_back(c);
            }
            if(!eager){
                frontier.erase(std::remove_if(frontier.begin(),frontier.end(),[&](int u){
                    return f.nodes[u].in.size()<4&&std::all_of(f.nodes[u].in.begin(),f.nodes[u].in.end(),
                        [&](int c){return f.nodes[c].literal>=0;});
                }),frontier.end());
            }
            if(frontier.size()>1){
                struct Fragment {int root;vector<Node> nodes;size_t discarded;};
                const int count=int(frontier.size());
                for(int first=0;first<count;first+=limit){
                    const int n=std::min(limit,count-first);
                    vector<Fragment> parts(n);
                    auto build=[&](int j){
                        Stats local;
                        SignedRank worker(f,local);
                        worker.order=order;worker.vars=vars;
                        int v=worker.compact(worker.compile(frontier[first+j]));
                        parts[j]={v,std::move(worker.nodes),local.signedReleased};
                    };
                    if(n==1)build(0);else tbb::parallel_for(0,n,build);
                    stats.bddLanes=std::max(stats.bddLanes,n);
                    stats.bddParts+=n;
                    stats.parallelBytes=std::max(stats.parallelBytes,n*bytes);
                    for(int j=0;j<n;++j){
                        auto& part=parts[j];
                        IDs remap(part.nodes.size());
                        remap[1]=1;
                        for(size_t k=2;k<part.nodes.size();++k){
                            const auto& v=part.nodes[k];
                            remap[k]=make(v.var,remap[v.lo],remap[v.hi]);
                        }
                        id[frontier[first+j]]=remap[part.root];
                        stats.signedReleased+=part.discarded;
                    }
                }
                // A descendant can have another parent outside a fragment.
                // Traverse from the root stopping only at imported outputs.
                std::fill(seen.begin(),seen.end(),0);
                stack.push_back(root);
                while(!stack.empty()){
                    int u=stack.back();stack.pop_back();
                    if(seen[u]||id[u]>=0)continue;
                    seen[u]=1;
                    for(int c:f.nodes[u].in)stack.push_back(c);
                }
                reachable.erase(std::remove_if(reachable.begin(),reachable.end(),
                    [&](int u){return !seen[u];}),reachable.end());
            }
        }
        for(int u:reachable){
            const auto& t=f.nodes[u];
            if(t.literal>=0){
                int sign=t.literal&1;
                id[u]=make(order[t.literal/2],sign,1-sign);
            }else{
                int v=int(t.all);
                IDs parts;
                for(int c:t.in)parts.push_back(id[c]);
                std::sort(parts.begin(),parts.end(),[&](int a,int b){return nodes[a].var>nodes[b].var;});
                for(int c:parts)v=apply(t.all,v,c);
                id[u]=v;
            }
        }
        return id[root];
    }
    // Drop transient Apply results before allocating any ranking cursors.
    // Children always have smaller IDs. The only surviving external ID is root.
    int compact(int root){
        if(root<2){nodes.resize(2);return root;}
        IDs remap(nodes.size(),-1);
        remap[root]=0;remap[0]=0;remap[1]=1;
        for(int i=int(nodes.size())-1;i>=2;--i)if(remap[i]>=0){
            auto& n=nodes[i];
            if(n.lo>=2)remap[n.lo]=0;
            if(n.hi>=2)remap[n.hi]=0;
        }
        int keep=2;
        for(int i=2;i<int(nodes.size());++i)if(remap[i]>=0){
            auto n=nodes[i];
            remap[i]=keep;
            nodes[keep++]={n.var,remap[n.lo],remap[n.hi]};
        }
        stats.signedReleased+=nodes.size()-keep;
        nodes.resize(keep);nodes.shrink_to_fit();
        rebuild();
        return remap[root];
    }
    void rebuild(){
        const int keep=int(nodes.size());
        size_t size=2048;
        while(size*2<size_t(keep)*3)size*=2;
        IDs(size).swap(table);
        vector<Cache>(std::min<size_t>(size,1048576)).swap(cache);
        for(int i=2;i<keep;++i)table[slot(nodes[i])]=i;
    }
    struct Diagram {int target;vector<Node> nodes;IDs vars;};
    int diagram(int root,int threads,size_t budget,bool eager,bool automatic){
        string key;
        if(f.cache){
            key=f.key;key.push_back(automatic?'a':'p');putInt(key,root);
            // Use the actual signed expression and incoming variable order.
            // Compaction can assign different internal IDs for equal gates.
            for(int v:vars)putInt(key,v);
            putInt(key,-1);
            for(int u:f.reachable(root)){
                const auto& t=f.nodes[u];
                putInt(key,u);putInt(key,t.literal);putInt(key,int(t.in.size()));
                key.push_back(t.all?'1':'0');
                for(int v:t.in)putInt(key,v);
            }
            if(auto d=f.cache->get<Diagram>(f.dag,key)){
                ++stats.bddHits;
                nodes=d->nodes;vars=d->vars;
                for(int i=0;i<int(vars.size());++i)order[vars[i]]=i;
                rebuild();
                return d->target;
            }
        }
        int target=compact(compile(root,threads,budget,eager));
        if(f.cache){
            auto d=std::make_shared<Diagram>(Diagram{target,nodes,vars});
            f.cache->put(f.dag,key,d,storage(d->nodes)+storage(d->vars));
        }
        return target;
    }
    // Explicit MaxSAT and tensor requests keep their chosen backend.
    // Translate only reachable decisions, once per Boolean residual.
    // An unspecified x must force BOTH cofactors. If a sign never occurs
    // in the source, its indicator cannot belong to any prime implicant.
    int proofs(Formula& target,int root){
        vector<int> result(nodes.size());
        result[1]=1;
        auto literal=[&](int x){
            auto it=f.atoms.find(x);
            return it==f.atoms.end()?0:it->second;
        };
        for(int i=2;i<int(nodes.size());++i){
            const auto& n=nodes[i];
            int x=2*vars[n.var],lo=result[n.lo],hi=result[n.hi];
            if(!lo)result[i]=target.gate(true,{literal(x),hi});
            else if(!hi)result[i]=target.gate(true,{literal(x+1),lo});
            else result[i]=target.gate(true,{target.gate(false,{literal(x),lo}),
                                            target.gate(false,{literal(x+1),hi})});
        }
        return result[root];
    }
    // A stream produces prime implicants in decreasing exact weight.
    // Items are immutable suffix lists. Child cursors are local to each
    // parent, even when their sorted output is shared by many parents.
    struct Item { Weight weight; int lit=-1,tail=-1; };
    struct Stream {
        IDs output;
        int both=0;
        int cursor[3]={0,0,0};
        bool done=false;
    };
    vector<Item> items{Item{}};
    vector<Stream> streams;
    int start(int u){
        if(nodes[u].stream>=0)return nodes[u].stream;
        int both=apply(true,nodes[u].lo,nodes[u].hi);
        if(streams.size()>=500000)throw runtime_error("Top-K signed residual budget reached; no unverified ranking returned");
        int id=int(streams.size());
        nodes[u].stream=id;
        auto& s=streams.emplace_back();
        s.both=both;
        if(!both)s.cursor[0]=-1;
        if(!nodes[u].lo||nodes[u].lo==both)s.cursor[1]=-1;
        if(!nodes[u].hi||nodes[u].hi==both)s.cursor[2]=-1;
        return id;
    }
    bool same(int a,int b)const{
        while(a!=b){
            if(items[a].lit!=items[b].lit)return false;
            a=items[a].tail;b=items[b].tail;
        }
        return true;
    }
    int get(int u,int index){
        if(u<2)return u&&index==0?0:-1;
        int id=start(u);
        // Recursive requests can relocate nodes, streams or items. Hold
        // only integer handles across a recursive call.
        const auto n=nodes[u];
        int child[]={streams[id].both,n.lo,n.hi};
        while(!streams[id].done&&int(streams[id].output.size())<=index){
            int best=-1,tail=-1,lit=-1;
            Weight score=Weight::bad();
            for(int i=0;i<3;++i){
                int pos=streams[id].cursor[i];
                if(pos<0)continue;
                int head=get(child[i],pos);
                if(head<0){streams[id].cursor[i]=-1;continue;}
                int atom=i?f.atoms.at(2*vars[n.var]+(i==1)):-1;
                const auto& w=items[head].weight;
                Weight candidate=i?f.costs.at(atom)*w:w;
                if(score<candidate){
                    score=std::move(candidate);best=i;tail=head;lit=atom;
                }
            }
            auto& s=streams[id];
            if(best<0){s.done=true;break;}
            ++s.cursor[best];
            if(!best){
                s.output.push_back(tail);
                continue;
            }
            // A prime of one cofactor either needs the current literal,
            // or already forces both cofactors. In the latter case it is
            // itself prime for their intersection, and its proper subset
            // score placed that exact suffix earlier in this same stream.
            if(s.both&&std::any_of(s.output.begin(),s.output.end(),[&](int t){return same(t,tail);})){
                ++stats.signedSkips;continue;
            }
            if(items.size()>=800000)throw runtime_error("Top-K signed ranking budget reached; no unverified ranking returned");
            s.output.push_back(int(items.size()));
            items.push_back({std::move(score),lit,tail});
        }
        const auto& output=streams[id].output;
        return index<int(output.size())?output[index]:-1;
    }
    Cuts solve(int root,int k,int threads=1,size_t budget=0,bool eager=false){
        int target=diagram(root,threads,budget,eager,true);
        Cuts result;
        for(int i=0;i<k;++i){
            int head=get(target,i);
            if(head<0)break;
            Cut c{items[head].weight,{}};
            for(int it=head;it;it=items[it].tail)c.lits.push_back(items[it].lit);
            canonical(c.lits);
            result.push_back(std::move(c));
        }
        stats.signedNodes=nodes.size()-2;
        stats.signedStreams=streams.size();
        stats.signedTerms=items.size()-1;
        return result;
    }
};
