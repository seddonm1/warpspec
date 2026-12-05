---------------------------- MODULE ListedSeqOps ----------------------------
(* Sequences typed by a listed set that is not every sequence over its
   elements (here: no value twice), cut with SubSeq and grown with Append. *)
EXTENDS Naturals, Sequences

VARIABLES log, cut, sent

Vals == 0..2
Logs == {l \in UNION {[1..n -> Vals] : n \in 0..3} :
             \A i, j \in 1..Len(l) : i # j => l[i] # l[j]}
Msg == [kind : {"Log"}, log : Logs]

Init == log = << >> /\ cut = 0 /\ sent = {}

Grow(v) ==
    /\ \A i \in 1..Len(log) : log[i] # v
    /\ log' = Append(log, v)
    /\ UNCHANGED <<cut, sent>>

Cut ==
    /\ cut < Len(log)
    /\ cut' = cut + 1
    /\ UNCHANGED <<log, sent>>

Send ==
    /\ sent' = sent \cup {[kind |-> "Log", log |-> SubSeq(log, cut + 1, Len(log))]}
    /\ UNCHANGED <<log, cut>>

Take(m) ==
    /\ Len(m.log) >= 1
    /\ \A i \in 1..Len(log) : log[i] # m.log[1]
    /\ Len(log) < 3
    /\ log' = Append(SubSeq(log, 1, cut), m.log[1])
    /\ cut' = cut
    /\ sent' = sent

Next == Cut \/ Send \/ (\E v \in Vals : Grow(v)) \/ (\E m \in sent : Take(m))

Spec == Init /\ [][Next]_<<log, cut, sent>>

TypeOK == log \in Logs /\ cut \in 0..3 /\ sent \subseteq Msg
=============================================================================
