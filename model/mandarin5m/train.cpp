// Fit the existing ZH01 format. Preserve the pronunciation inventory for fixed comparisons.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>
using namespace std;
using Table = unordered_map<uint64_t,uint32_t>;
void writeBE(ostream& f,uint64_t x,int n){
    while(n--) f.put(char(x>>(8*n)));
}
using Rows=vector<pair<uint64_t,uint32_t>>;
Rows frequent(Table& counts,size_t limit){
    Rows v;
    for(auto p:counts) if(p.second>=3) v.push_back(p);
    counts.clear();
    if(v.size()>limit){
        nth_element(v.begin(),v.begin()+limit,v.end(),[](const auto& a,const auto& b){
            return a.second==b.second?a.first<b.first:a.second>b.second;
        });
        v.resize(limit);
    }
    sort(v.begin(),v.end());
    return v;
}
void encode(ostream& f,const Rows& rows,int width){
    for(auto [k,count]:rows){
        writeBE(f,k,width);
        f.put(char(min(255L,lround(16*log2(count+1.0)))));
    }
}
int main(int argc,char** argv){
    if(argc!=4)return 1;
    ifstream old(argv[1],ios::binary), data(argv[2]);
    string header(16,0);
    old.read(header.data(),16);
    if(header.substr(0,4)!="ZH01"||!data)return 2;
    unsigned size=0;
    for(int i=4;i<8;i++)size=256*size+uint8_t(header[i]);
    string groups(size,0);
    old.read(groups.data(),size);
    if(!old)return 3;
    Table pairs,triples;
    pairs.reserve(4000000);
    triples.reserve(40000000);
    string row;
    int lines=0;
    while(getline(data,row)){
        uint64_t last=0;
        auto pos=row.find('\t');
        if(pos==string::npos)return 4;
        int run=0;
        for(size_t i=pos+1;i<row.size();){
            unsigned a=uint8_t(row[i++]);
            if(a<0xe4||a>0xe9||i+1>=row.size()){run=0;continue;}
            unsigned c=((a&15)<<12)|((row[i]&63)<<6)|(row[i+1]&63);
            i+=2;
            if(c<0x4e00||c>0x9fff){run=0;continue;}
            last=(last<<16)|c;
            if(++run>=2)++pairs[uint32_t(last)];
            if(run>=3)++triples[last&0xffffffffffffULL];
        }
        ++lines;
    }
    cerr<<lines<<" sentences, "<<pairs.size()<<" pairs, "<<triples.size()<<" triples\n";
    if(lines!=5000000)return 5;
    auto bi=frequent(pairs,1600000);
    auto tri=frequent(triples,4800000);
    ofstream out(argv[3],ios::binary);
    out.write(header.data(),8);
    writeBE(out,bi.size(),4);
    writeBE(out,tri.size(),4);
    out<<groups;
    encode(out,bi,4);
    encode(out,tri,6);
    return out.flush()?0:6;
}
