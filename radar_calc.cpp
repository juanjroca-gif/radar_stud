
#include <cmath>
#include <iostream>
#include <iomanip>

const double c =3*1e8;
double wavelength(
    const double fc)    
{
    return c/fc;
}
double Propagation_delay(
    const double R)    
{
    return 2*R/c;
}
double chirp_slope(
    const double B,
    const double T_r)    
{
    return B/T_r;//S
}
double beat_freq(
    const double R,
     const double B,
    const double T_r)    
{
    return 2*chirp_slope(B,T_r)*R/c;
}
double range(
    const double R,
     const double B,
    const double T_r) 
{
    return c*beat_freq(R,B,T_r)/(2*chirp_slope( B,  T_r));
}
double range_resolution(
     const double B)    
{
    return c/(2*B);
}
double max_unambg_spd(
     const double Tc,
    const double fc)    
{
    return wavelength(fc)/(4*Tc);
}
double velocity_res(
     const double Tc,
     const double N,
    const double fc)    
{
    return wavelength(fc)/(2*N*Tc);
}


int main()
{
    double B=2*1e9;//Bandwith
    double fc=77*1e9;//carrier frequency
    double Tr=40*1e-6;//Chirp ramp duration
    double Tc=50*1e-6;//Chirp repetition interval
    double N=128;//Number of chirps
    
    std::cout << "Chirp slope: " << chirp_slope(B,Tr) <<"\n";
    std::cout << "Beat frequency: " << beat_freq(30,1e9,50e-6) <<"\n";
    std::cout << "Range resolution: " << range_resolution(B) <<"\n";
    std::cout << "Max unamboguous speed: " << max_unambg_spd(Tc,fc) <<"\n";
    std::cout << "Velocity res: " << velocity_res(Tc,N,fc) <<"\n";
    
}