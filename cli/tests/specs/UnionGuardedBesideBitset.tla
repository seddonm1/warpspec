---------------------- MODULE UnionGuardedBesideBitset ----------------------
(* A conditional set whose members are records with a sequence field,
   unioned with a set built over other records. The conditional members are
   too varied to list, so the built set's universe has no place for them. *)
EXTENDS Naturals, Sequences
VARIABLES hist, sent, on

Nodes == {1, 2}
Note(b, n) == [kind |-> "Note", to |-> b, n |-> n, h |-> hist[n]]
Whole(b) == [kind |-> "Whole", to |-> b, h |-> hist]

TypeOK ==
    /\ hist \in UNION {[1..n -> Nodes] : n \in 0..1}
    /\ on \in BOOLEAN
    /\ sent \subseteq [kind : {"Note"}, to : Nodes, n : 1..1, h : Nodes]
                 \cup [kind : {"Whole"}, to : Nodes, h : UNION {[1..n -> Nodes] : n \in 0..1}]

Init == hist = << >> /\ sent = {} /\ on = FALSE

Grow(x) == Len(hist) = 0 /\ hist' = Append(hist, x) /\ UNCHANGED <<sent, on>>
Flip == on' = ~on /\ UNCHANGED <<hist, sent>>
Tell ==
    /\ sent' = sent \cup ({Note(b, n) : b \in Nodes, n \in 1..Len(hist)}
                          \cup (IF on THEN {Whole(b) : b \in Nodes} ELSE {}))
    /\ UNCHANGED <<hist, on>>

Next == (\E x \in Nodes : Grow(x)) \/ Flip \/ Tell
Spec == Init /\ [][Next]_<<hist, sent, on>>
=============================================================================
