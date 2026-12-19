 **Decisions made while engineering this model**
 
 # we can't inspect real transaction so here is realistic fake transaction dataset containing 6.3 million rows in 744 hours
Train on earlier day and testing on later days
# paysim handle fraud cases by not updating the newbalanceOrig and newbalanceDest so we won't directly feed these two feature otherwise model would get the cheetcode that whenever these columsn dont get updated flag it to be fraudalent transcation but in real life i need to predict before this happen and not depent on this