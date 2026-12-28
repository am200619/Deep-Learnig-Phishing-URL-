"""Usage: python predict.py input.csv output.csv   (input has column 'url' or 'events')"""
import sys, re
import numpy as np, pandas as pd, torch, torch.nn as nn

# <cnn>
class CharCNN(nn.Module):
    def __init__(self, V):
        super().__init__()
        self.emb=nn.Embedding(V, 32, padding_idx=0)
        self.conv=nn.Conv1d(32, 128, kernel_size=5)
        self.drop=nn.Dropout(0.3)
        self.out=nn.Linear(128, 1)
    def forward(self, x):
        h=torch.relu(self.conv(self.emb(x).transpose(1,2)))
        return self.out(self.drop(h.amax(dim=2))).squeeze(1)

def encode_urls(urls, vocab, L):
    X=np.zeros((len(urls), max(L,5)), dtype=np.int64)
    for i,u in enumerate(urls):
        ids=[vocab.get(c,1) for c in str(u)[:L]]
        X[i,:len(ids)]=ids
    return torch.from_numpy(X)
# </cnn>

# <rnn>
class LogGRU(nn.Module):
    def __init__(self, E):
        super().__init__()
        self.emb=nn.Embedding(E, 16, padding_idx=0)
        self.gru=nn.GRU(16, 64, batch_first=True)
        self.out=nn.Linear(64, 1)
    def forward(self, x):
        lengths=(x!=0).sum(1).clamp(min=1).cpu()
        packed=nn.utils.rnn.pack_padded_sequence(self.emb(x), lengths, batch_first=True, enforce_sorted=False)
        _,h=self.gru(packed)
        return self.out(h[-1]).squeeze(1)

def encode_events(seqs, vocab, L):
    X=np.zeros((len(seqs), L), dtype=np.int64)
    for i,s in enumerate(seqs):
        ids=[vocab.get(e,1) for e in s[:L]]
        X[i,:len(ids)]=ids
    return torch.from_numpy(X)
# </rnn>

def main(inp, out):
    df=pd.read_csv(inp)
    if 'url' in df.columns:
        ck=torch.load('models/cnn.pt', map_location='cpu')
        model=CharCNN(len(ck['vocab'])+2); X=encode_urls(df.url.tolist(), ck['vocab'], ck['L'])
    elif 'events' in df.columns:
        ck=torch.load('models/rnn.pt', map_location='cpu')
        model=LogGRU(len(ck['vocab'])+2)
        X=encode_events([re.findall(r'E\d+', str(s)) for s in df.events], ck['vocab'], ck['L'])
    else:
        sys.exit("Input CSV needs a column 'url' or 'events'")
    model.load_state_dict(ck['state']); model.eval()
    with torch.no_grad():
        df['score']=torch.cat([torch.sigmoid(model(X[i:i+512])) for i in range(0,len(X),512)]).numpy()
    df['alert']=(df.score>=ck['threshold']).astype(int)
    df.to_csv(out, index=False)
    print(df.head(20).to_string())

if __name__=='__main__':
    main(sys.argv[1], sys.argv[2])
