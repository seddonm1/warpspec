---------------------- MODULE UnionLiteralBesideBitset ----------------------
(* A set literal whose member is a record with a sequence field, unioned with
   a conditional set of another record kind. The literal's member is too
   varied to list, so the conditional set's universe has no place for it. *)
EXTENDS Naturals, Sequences

VARIABLES sent, flag, hist

Hists == {<< >>} \cup {<<n>> : n \in 0..1}

Hello == [kind : {"Hello"}, h : Hists]
Bye == [kind : {"Bye"}]

Init == sent = {} /\ flag = FALSE /\ hist = << >>

Raise == ~flag /\ flag' = TRUE /\ UNCHANGED <<sent, hist>>

Send(n) ==
    LET hello == [kind |-> "Hello", h |-> Append(hist, n)]
    IN /\ Len(hist) = 0
       /\ hist' = Append(hist, n)
       /\ sent' = sent \cup ({hello} \cup (IF flag THEN {[kind |-> "Bye"]} ELSE {}))
       /\ flag' = flag

Next == Raise \/ \E n \in 0..1 : Send(n)

Spec == Init /\ [][Next]_<<sent, flag, hist>>

TypeOK == sent \subseteq Hello \cup Bye /\ flag \in BOOLEAN /\ hist \in Hists
=============================================================================
